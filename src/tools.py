"""
Tool Registry for the Discharge Summary Agent
==============================================
Implements all tools the agent can call. Tools are robust:
they retry on failure, return structured error info instead of crashing,
and never silently swallow errors.
"""

import json
import time
import random
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .agent import AgentState
    from .trace import AgentTrace


# ── Mock drug interaction database ────────────────────────────────────────────
DRUG_INTERACTIONS = {
    frozenset(["meropenem", "valproate"]): {
        "severity": "HIGH",
        "description": "Meropenem significantly reduces valproate levels, risking seizures. Monitor closely or avoid combination."
    },
    frozenset(["lantus", "metformin"]): {
        "severity": "LOW",
        "description": "Combination commonly used in T2DM. Monitor blood glucose. No significant pharmacokinetic interaction."
    },
    frozenset(["tramadol", "ssri"]): {
        "severity": "HIGH",
        "description": "Risk of serotonin syndrome. Avoid combination where possible."
    },
    frozenset(["ciprofloxacin", "insulin"]): {
        "severity": "MEDIUM",
        "description": "Fluoroquinolones can alter blood glucose. Monitor GRBS closely."
    },
    frozenset(["lopiramide", "ondansetron"]): {
        "severity": "MEDIUM",
        "description": "Both prolong QT interval. Consider ECG monitoring."
    },
}

# ── Known drug normalizations ──────────────────────────────────────────────────
DRUG_ALIASES = {
    "emeset": "ondansetron",
    "raciper": "esomeprazole",
    "pan": "pantoprazole",
    "dolo": "paracetamol/acetaminophen",
    "sumol": "paracetamol/acetaminophen",
    "actrapid": "regular insulin",
    "h.actrapid": "regular insulin",
    "lantus": "insulin glargine",
    "meronam": "meropenem",
    "meromac": "meropenem",
    "happynerve plus": "methylcobalamin+alpha lipoic acid",
    "zedott": "ondansetron",
    "oflox tz": "ofloxacin+tinidazole",
    "lopiramide": "loperamide",
    "entro": "racecadotril",
    "meftal spas": "mefenamic acid+dicyclomine",
}


class ToolRegistry:
    """Manages tool execution with retry logic and error handling."""

    def __init__(self, state: "AgentState", trace: "AgentTrace"):
        self.state = state
        self.trace = trace
        self._tool_map = {
            "extract_pdf": self._extract_pdf,
            "check_drug_interaction": self._check_drug_interaction,
            "flag_for_review": self._flag_for_review,
            "compose_summary": self._compose_summary,
            "done": self._done,
        }

    def execute(self, action: dict, max_retries: int = 2) -> dict:
        """Execute a tool action with retry logic."""
        tool_name = action.get("tool", "unknown")

        if tool_name not in self._tool_map:
            return {
                "status": "error",
                "message": f"Unknown tool: {tool_name}. Available: {list(self._tool_map.keys())}"
            }

        last_error = None
        for attempt in range(1, max_retries + 2):
            try:
                result = self._tool_map[tool_name](action)
                if attempt > 1:
                    result["_retried"] = True
                    result["_attempts"] = attempt
                return result
            except Exception as e:
                last_error = e
                if attempt <= max_retries:
                    time.sleep(0.5 * attempt)  # backoff

        return {
            "status": "error",
            "tool": tool_name,
            "message": f"Tool failed after {max_retries + 1} attempts: {str(last_error)}",
            "fallback": "Proceeding without this tool result. Mark relevant fields as [MISSING]."
        }

    # ── Individual tools ───────────────────────────────────────────────────────

    def _extract_pdf(self, action: dict) -> dict:
        """
        Extract text from a PDF file.
        In production this would use pdfplumber/pymupdf.
        Here we use the pre-extracted content stored in state.extracted_content,
        which was populated by the runner before the agent loop starts.
        """
        filename = action.get("file", "")

        # Check if already extracted
        if filename in self.state.extracted_content:
            content = self.state.extracted_content[filename]
            return {
                "status": "ok",
                "file": filename,
                "content": content,
                "char_count": len(content),
                "cached": True
            }

        # Try to find the file in available sources
        # In the real system, this would call pdfplumber
        available = list(self.state.extracted_content.keys())
        if not available:
            return {
                "status": "error",
                "file": filename,
                "message": f"File not found: {filename}. Available files: {available}"
            }

        # Fuzzy match
        for key in available:
            if filename.lower() in key.lower() or key.lower() in filename.lower():
                content = self.state.extracted_content[key]
                return {
                    "status": "ok",
                    "file": key,
                    "content": content,
                    "char_count": len(content),
                    "note": f"Matched '{filename}' to '{key}'"
                }

        return {
            "status": "not_found",
            "file": filename,
            "available_files": available,
            "message": "File not found. Agent should proceed with available files."
        }

    def _check_drug_interaction(self, action: dict) -> dict:
        """Check for known drug-drug interactions."""
        drugs_raw = action.get("drugs", [])
        if not drugs_raw:
            return {"status": "error", "message": "No drugs provided"}

        # Normalize drug names
        drugs_normalized = []
        for d in drugs_raw:
            d_lower = d.lower().strip()
            normalized = DRUG_ALIASES.get(d_lower, d_lower)
            drugs_normalized.append(normalized)

        interactions_found = []

        for i in range(len(drugs_normalized)):
            for j in range(i + 1, len(drugs_normalized)):
                pair = frozenset([drugs_normalized[i], drugs_normalized[j]])
                # Check exact match
                if pair in DRUG_INTERACTIONS:
                    interaction = DRUG_INTERACTIONS[pair]
                    interactions_found.append({
                        "drug_a": drugs_normalized[i],
                        "drug_b": drugs_normalized[j],
                        "severity": interaction["severity"],
                        "description": interaction["description"]
                    })
                    # Auto-escalate HIGH severity
                    if interaction["severity"] == "HIGH":
                        flag = (
                            f"[DRUG INTERACTION - HIGH SEVERITY] {drugs_normalized[i]} + "
                            f"{drugs_normalized[j]}: {interaction['description']}"
                        )
                        if flag not in self.state.flags:
                            self.state.flags.append(flag)

        result = {
            "status": "ok",
            "drugs_checked": drugs_normalized,
            "original_names": drugs_raw,
            "interactions_found": interactions_found,
            "interaction_count": len(interactions_found),
        }

        if not interactions_found:
            result["message"] = "No known interactions found in mock database. Clinical pharmacist review recommended for complete assessment."

        return result

    def _flag_for_review(self, action: dict) -> dict:
        """Flag an issue for clinician review."""
        reason = action.get("reason", "Unspecified concern")
        severity = action.get("severity", "medium").upper()

        flag = f"[FLAG - {severity}] {reason}"
        if flag not in self.state.flags:
            self.state.flags.append(flag)

        return {
            "status": "ok",
            "flag_added": flag,
            "total_flags": len(self.state.flags)
        }

    def _compose_summary(self, action: dict) -> dict:
        """
        Signal to agent that it should now write the full structured summary
        into state.facts. The actual composition is done by the LLM in the
        next iteration after this tool returns the schema.
        """
        # Return the schema the agent must fill in
        schema = {
            "patient_name": "string or MISSING",
            "patient_age_gender": "string or MISSING",
            "mrn": "string or MISSING",
            "ip_number": "string or MISSING",
            "admission_date": "date string or MISSING",
            "discharge_date": "date string or MISSING",
            "department": "string or MISSING",
            "attending_physician": "string or MISSING",
            "principal_diagnosis": "string - primary diagnosis",
            "secondary_diagnoses": ["list of secondary diagnoses"],
            "allergies": "string - allergies or NKDA",
            "chief_complaints": "string",
            "history_present_illness": "string",
            "past_history": "string",
            "admission_vitals": {
                "bp": "value",
                "hr": "value",
                "temp": "value",
                "spo2": "value",
                "rr": "value",
                "grbs": "value if available"
            },
            "lab_results": {"test_name": "result (date)"},
            "imaging_results": {"study": "findings"},
            "ecg_echo": {"study": "findings"},
            "hospital_course": "Narrative paragraph describing hospital course",
            "procedures": ["list of procedures performed"],
            "admission_medications": ["drug name, dose, route, frequency"],
            "discharge_medications": ["drug name, dose, route, frequency, duration"],
            "medication_changes": ["description of changes from admission to discharge"],
            "medication_reconciliation_flags": ["any changes without documented reason"],
            "discharge_condition": "Hemodynamically stable / improved / etc.",
            "follow_up_instructions": "string",
            "pending_results": ["list of pending results"]
        }

        return {
            "status": "ok",
            "message": (
                "Now populate state.facts with all sourced data. "
                "Use the schema below. For any field you cannot source from documents, "
                "use the string '[MISSING - requires clinician input]'. "
                "For pending labs use '[PENDING]'. "
                "For conflicts use '[CONFLICT: <describe>]'."
            ),
            "schema": schema,
            "instruction": (
                "Return a JSON action: "
                '{"tool": "update_facts", "facts": { <filled schema> }}'
            )
        }

    def _done(self, action: dict) -> dict:
        """Signal that the agent loop is complete."""
        self.state.done = True
        return {
            "status": "ok",
            "message": "Agent loop complete. Discharge summary draft ready for clinician review.",
            "iterations_used": self.state.iteration,
            "flags": self.state.flags,
            "pending_results": self.state.pending_results,
        }

    # ── Dynamic tool registration (for update_facts called inline) ────────────
    def execute(self, action: dict, max_retries: int = 2) -> dict:
        """Execute a tool action with retry logic."""
        tool_name = action.get("tool", "unknown")

        # Handle update_facts inline - agent writes extracted facts
        if tool_name == "update_facts":
            return self._update_facts(action)

        if tool_name not in self._tool_map:
            return {
                "status": "error",
                "message": f"Unknown tool: {tool_name}. Available: {list(self._tool_map.keys()) + ['update_facts']}"
            }

        last_error = None
        for attempt in range(1, max_retries + 2):
            try:
                result = self._tool_map[tool_name](action)
                if attempt > 1:
                    result["_retried"] = True
                    result["_attempts"] = attempt
                return result
            except Exception as e:
                last_error = e
                if attempt <= max_retries:
                    time.sleep(0.3 * attempt)

        return {
            "status": "error",
            "tool": tool_name,
            "message": f"Tool failed after {max_retries + 1} attempts: {str(last_error)}",
        }

    def _update_facts(self, action: dict) -> dict:
        """Agent writes extracted facts into state."""
        facts = action.get("facts", {})
        if not facts:
            return {"status": "error", "message": "No facts provided in update_facts action"}

        # Merge into state.facts
        self.state.facts.update(facts)

        # Extract pending results and add to state
        pending = facts.get("pending_results", [])
        if isinstance(pending, list):
            for p in pending:
                if p and p not in self.state.pending_results:
                    self.state.pending_results.append(p)

        # Extract any medication reconciliation flags
        recon_flags = facts.get("medication_reconciliation_flags", [])
        if isinstance(recon_flags, list):
            for f in recon_flags:
                if f and f not in self.state.flags:
                    self.state.flags.append(f"[MEDICATION RECONCILIATION] {f}")

        return {
            "status": "ok",
            "fields_updated": list(facts.keys()),
            "total_facts_in_state": len(self.state.facts),
            "message": "Facts saved. Call 'done' when summary is complete."
        }