"""
Agent Trace & Observability
===========================
Records every reasoning step, tool call, input, result, and decision
in a structured, human-readable trace. Emitted to console and saved as JSON.
"""

import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional
from datetime import datetime


@dataclass
class TraceStep:
    """One iteration of the agent loop."""
    iteration: int
    phase: str = ""
    reasoning: str = ""
    tool_chosen: str = ""
    action: dict = field(default_factory=dict)
    tool_result: Any = None
    llm_response_raw: str = ""
    status: str = "pending"   # ok | error | skipped
    error: str = ""
    traceback: str = ""
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")

    def to_dict(self) -> dict:
        return {
            "iteration": self.iteration,
            "timestamp": self.timestamp,
            "phase": self.phase,
            "reasoning": self.reasoning,
            "tool_chosen": self.tool_chosen,
            "action": self.action,
            "tool_result_preview": str(self.tool_result)[:500] if self.tool_result else None,
            "status": self.status,
            "error": self.error if self.error else None,
        }

    def pretty_print(self) -> str:
        lines = [
            f"┌─ Step {self.iteration} {'─'*50}",
            f"│ Status   : {self.status.upper()}",
            f"│ Tool     : {self.tool_chosen}",
            f"│ Reasoning: {self.reasoning[:300]}{'...' if len(self.reasoning) > 300 else ''}",
        ]
        if self.action:
            action_str = json.dumps(self.action, indent=2)
            for line in action_str.split("\n")[:8]:
                lines.append(f"│ Action   : {line}")
        if self.tool_result:
            result_str = str(self.tool_result)[:400]
            lines.append(f"│ Result   : {result_str}")
        if self.error:
            lines.append(f"│ ERROR    : {self.error}")
        lines.append(f"└{'─'*55}")
        return "\n".join(lines)


class AgentTrace:
    """Full trace of an agent run."""

    def __init__(self, patient_id: str):
        self.patient_id = patient_id
        self.started_at = datetime.utcnow().isoformat() + "Z"
        self.finished_at: Optional[str] = None
        self.steps: list[TraceStep] = []
        self.events: list[dict] = []

    def add_step(self, step: TraceStep):
        self.steps.append(step)
        # Print readable trace to console
        print(step.pretty_print())

    def log_event(self, event_type: str, data: dict = None):
        event = {
            "type": event_type,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "data": data or {}
        }
        self.events.append(event)
        print(f"[EVENT] {event_type}: {json.dumps(data or {})}")

    def to_dict(self) -> dict:
        self.finished_at = datetime.utcnow().isoformat() + "Z"
        return {
            "patient_id": self.patient_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "total_steps": len(self.steps),
            "events": self.events,
            "steps": [s.to_dict() for s in self.steps],
        }

    def to_readable_trace(self) -> str:
        """Human-readable trace string for the output file."""
        lines = [
            "=" * 70,
            f"AGENT TRACE — Patient: {self.patient_id}",
            f"Started : {self.started_at}",
            f"Steps   : {len(self.steps)}",
            "=" * 70,
            "",
        ]
        for step in self.steps:
            lines.append(step.pretty_print())
            lines.append("")

        lines.append("EVENTS:")
        for ev in self.events:
            lines.append(f"  [{ev['timestamp']}] {ev['type']}: {json.dumps(ev.get('data', {}))}")

        return "\n".join(lines)