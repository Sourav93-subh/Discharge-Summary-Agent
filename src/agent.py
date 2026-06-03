"""
Discharge Summary Agent - Core Agent Loop
==========================================
A real agentic loop that plans, uses tools, re-plans based on findings,
enforces the no-fabrication guardrail, and caps iteration to prevent runaway.
"""

import json
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Optional
from datetime import datetime

from .tools import ToolRegistry
from .llm import call_llm
from .guardrails import validate_no_fabrication
from .trace import AgentTrace, TraceStep


MAX_ITERATIONS = 20  # Hard cap on agent loop iterations


@dataclass
class AgentState:
    """Mutable state carried across agent loop iterations."""
    patient_id: str
    source_files: list[str]
    extracted_content: dict[str, str] = field(default_factory=dict)
    facts: dict[str, Any] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)          # clinician review flags
    conflicts: list[str] = field(default_factory=list)      # conflicting info
    pending_results: list[str] = field(default_factory=list)
    missing_fields: list[str] = field(default_factory=list)
    iteration: int = 0
    done: bool = False
    error: Optional[str] = None


SYSTEM_PROMPT = """You are a clinical AI assistant helping produce structured discharge summary DRAFTS for clinician review.

ABSOLUTE RULES:
1. NEVER invent, guess, or infer clinical facts not present in source documents.
2. If a required field has no source data, mark it as [MISSING - requires clinician input].
3. If data is pending (e.g. culture result awaited), mark it [PENDING].
4. If two source documents conflict on a clinical fact, mark it [CONFLICT - flag for clinician review: <describe conflict>].
5. If a medication was added/stopped/changed with no documented reason, flag it [RECONCILIATION NEEDED].
6. This is ALWAYS a draft. Never present it as a finalized clinical document.
7. If a drug interaction or safety concern arises, ESCALATE immediately.

You operate in a structured loop. At each step you:
- Reason about what information you have and what you still need
- Choose a tool to call, OR declare the summary ready to compose
- Return a JSON action

Available tools:
- extract_pdf: {"tool": "extract_pdf", "file": "<filename>"} - Extract text from a PDF
- check_drug_interaction: {"tool": "check_drug_interaction", "drugs": ["drug1", "drug2"]} - Check interactions
- flag_for_review: {"tool": "flag_for_review", "reason": "<reason>", "severity": "high|medium|low"}
- compose_summary: {"tool": "compose_summary"} - Compile final structured summary from gathered facts
- done: {"tool": "done"} - Signal agent loop complete

Respond ONLY with valid JSON. No prose outside JSON.

Format:
{
  "reasoning": "<your step-by-step clinical reasoning>",
  "action": <tool call object above>
}
"""


def run_agent(patient_id: str, source_files: list[str], verbose: bool = True) -> dict:
    """
    Main agent loop. Returns the final discharge summary dict with trace.
    """
    trace = AgentTrace(patient_id=patient_id)
    state = AgentState(patient_id=patient_id, source_files=source_files)
    tools = ToolRegistry(state=state, trace=trace)

    # Build initial planning message
    messages = [
        {
            "role": "user",
            "content": (
                f"Patient ID: {patient_id}\n"
                f"Source files available: {json.dumps(source_files)}\n\n"
                "Please produce a structured discharge summary draft from these source documents.\n"
                "Begin by planning which files to extract, then extract them, then compose the summary.\n"
                "Remember: never fabricate any clinical fact."
            )
        }
    ]

    trace.log_event("AGENT_START", {"patient_id": patient_id, "files": source_files})

    while not state.done and state.iteration < MAX_ITERATIONS:
        state.iteration += 1
        step = TraceStep(iteration=state.iteration)

        try:
            # ── LLM CALL ──────────────────────────────────────────────────────
            step.phase = "LLM_CALL"
            llm_response = call_llm(
                messages=messages,
                system_prompt=SYSTEM_PROMPT,
                max_tokens=2000
            )
            step.llm_response_raw = llm_response

            # Parse JSON response
            try:
                parsed = json.loads(llm_response)
                reasoning = parsed.get("reasoning", "")
                action = parsed.get("action", {})
            except json.JSONDecodeError:
                # Try to extract JSON from markdown code block
                import re
                match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', llm_response, re.DOTALL)
                if match:
                    parsed = json.loads(match.group(1))
                    reasoning = parsed.get("reasoning", "")
                    action = parsed.get("action", {})
                else:
                    raise ValueError(f"Could not parse LLM response as JSON: {llm_response[:300]}")

            step.reasoning = reasoning
            step.action = action
            tool_name = action.get("tool", "unknown")
            step.tool_chosen = tool_name

            if verbose:
                print(f"\n{'='*60}")
                print(f"[Iteration {state.iteration}] Tool: {tool_name}")
                print(f"Reasoning: {reasoning[:200]}...")

            # ── TOOL EXECUTION ────────────────────────────────────────────────
            step.phase = "TOOL_EXEC"
            result = tools.execute(action)
            step.tool_result = result

            if verbose:
                result_preview = str(result)[:200] if result else "None"
                print(f"Result: {result_preview}")

            # ── MESSAGES UPDATE ───────────────────────────────────────────────
            # Add assistant turn
            messages.append({"role": "assistant", "content": llm_response})

            # Add tool result as user turn
            messages.append({
                "role": "user",
                "content": f"Tool result for {tool_name}:\n{json.dumps(result, indent=2)}\n\nContinue. Remember the no-fabrication rule."
            })

            step.status = "ok"

            # Check termination
            if tool_name == "done":
                state.done = True

        except Exception as e:
            step.status = "error"
            step.error = str(e)
            step.traceback = traceback.format_exc()

            if verbose:
                print(f"[ERROR in iteration {state.iteration}]: {e}")

            # Inject error into messages so agent can recover
            messages.append({
                "role": "user",
                "content": (
                    f"[SYSTEM ERROR] Tool execution failed: {str(e)}\n"
                    "Please continue with what you have. If you cannot proceed, call the 'done' tool."
                )
            })

            state.error = str(e)
            # Don't crash - let agent try to recover up to cap

        finally:
            trace.add_step(step)

    if state.iteration >= MAX_ITERATIONS and not state.done:
        trace.log_event("ITERATION_CAP_HIT", {"iterations": state.iteration})
        state.flags.append(f"[WARNING] Agent reached iteration cap ({MAX_ITERATIONS}). Summary may be incomplete.")

    # Build final output
    summary = _build_final_summary(state)
    summary["_trace"] = trace.to_dict()
    summary["_agent_metadata"] = {
        "patient_id": patient_id,
        "iterations": state.iteration,
        "flags_count": len(state.flags),
        "conflicts_count": len(state.conflicts),
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "status": "DRAFT - FOR CLINICIAN REVIEW ONLY"
    }

    trace.log_event("AGENT_COMPLETE", {"summary_sections": list(summary.keys())})

    return summary


def _build_final_summary(state: AgentState) -> dict:
    """Assemble the final structured summary from agent state."""
    facts = state.facts

    def get(key, default="[MISSING - requires clinician input]"):
        val = facts.get(key)
        if val is None or val == "":
            state.missing_fields.append(key) if key not in state.missing_fields else None
            return default
        return val

    return {
        "DISCHARGE_SUMMARY_DRAFT": {
            "HEADER": {
                "patient_name": get("patient_name"),
                "patient_age_gender": get("patient_age_gender"),
                "mrn": get("mrn"),
                "ip_number": get("ip_number"),
                "admission_date": get("admission_date"),
                "discharge_date": get("discharge_date"),
                "department": get("department"),
                "attending_physician": get("attending_physician"),
            },
            "DIAGNOSES": {
                "principal_diagnosis": get("principal_diagnosis"),
                "secondary_diagnoses": facts.get("secondary_diagnoses", []),
            },
            "ALLERGIES": get("allergies"),
            "CHIEF_COMPLAINTS": get("chief_complaints"),
            "HISTORY": {
                "present_illness": get("history_present_illness"),
                "past_history": get("past_history"),
            },
            "ADMISSION_VITALS": facts.get("admission_vitals", {}),
            "INVESTIGATIONS": {
                "laboratory": facts.get("lab_results", {}),
                "imaging": facts.get("imaging_results", {}),
                "ecg_echo": facts.get("ecg_echo", {}),
            },
            "HOSPITAL_COURSE": get("hospital_course"),
            "PROCEDURES": facts.get("procedures", []),
            "MEDICATIONS": {
                "admission_medications": facts.get("admission_medications", []),
                "discharge_medications": facts.get("discharge_medications", []),
                "medication_changes": facts.get("medication_changes", []),
                "reconciliation_flags": facts.get("medication_reconciliation_flags", []),
            },
            "DISCHARGE_CONDITION": get("discharge_condition"),
            "FOLLOW_UP_INSTRUCTIONS": get("follow_up_instructions"),
            "PENDING_RESULTS": state.pending_results if state.pending_results else facts.get("pending_results", []),
            "CLINICIAN_FLAGS": state.flags,
            "CONFLICTS_DETECTED": state.conflicts,
            "MISSING_FIELDS": state.missing_fields,
        }
    }