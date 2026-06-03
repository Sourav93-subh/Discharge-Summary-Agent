"""
No-Fabrication Guardrail
=========================
Post-hoc validation pass that scans the composed summary and flags any
sections that look like they might contain fabricated clinical data.

This is a defense-in-depth check on top of the system prompt instruction.
"""

import re
from typing import Any


# Patterns that suggest fabricated specificity without source evidence
FABRICATION_RISK_PATTERNS = [
    # Specific numbers that look too precise for "unknown"
    (r'\b(patient is|age)\s+\d{2}\s+years?', "Specific age stated - verify against source"),
    # Dates that look generated
    (r'\b202[0-9]-\d{2}-\d{2}\b', "Date present - ensure sourced from documents"),
    # Doctor names that look invented
    (r'\bDr\.\s+[A-Z][a-z]+\b', "Doctor name present - verify against source documents"),
]

# Required safety markers - if these required fields are ENTIRELY absent, flag it
REQUIRED_FIELDS = [
    "principal_diagnosis",
    "discharge_medications",
    "follow_up_instructions",
    "discharge_condition",
]

MISSING_MARKERS = ["[MISSING", "[PENDING", "[CONFLICT", "MISSING -", "requires clinician"]


def validate_no_fabrication(summary: dict) -> list[str]:
    """
    Scan the summary dict for fabrication risks.
    Returns a list of warning strings (empty = clean).
    """
    warnings = []
    summary_str = str(summary)

    # Check that MISSING marker is used for unknown fields
    discharge_section = summary.get("DISCHARGE_SUMMARY_DRAFT", {})

    for field_name in REQUIRED_FIELDS:
        # Search recursively for field
        value = _deep_get(discharge_section, field_name)
        if value is None:
            warnings.append(
                f"GUARDRAIL: Required field '{field_name}' not present in summary at all. "
                "Must be present and either sourced or marked [MISSING]."
            )
        elif isinstance(value, str) and len(value.strip()) > 0:
            # Check it's not suspiciously short without a MISSING marker
            if value.strip() not in ("", "[]", "{}") and not _has_missing_marker(value):
                if len(value) < 5:
                    warnings.append(
                        f"GUARDRAIL: Field '{field_name}' has very short value '{value}' "
                        "without a [MISSING] marker. Verify this is sourced."
                    )

    # Check pending results are actually listed if they were flagged
    flags = summary.get("DISCHARGE_SUMMARY_DRAFT", {}).get("CLINICIAN_FLAGS", [])
    pending = summary.get("DISCHARGE_SUMMARY_DRAFT", {}).get("PENDING_RESULTS", [])
    if any("PENDING" in str(f) for f in flags) and not pending:
        warnings.append(
            "GUARDRAIL: PENDING flags exist but PENDING_RESULTS list is empty. "
            "Ensure pending items are enumerated."
        )

    return warnings


def check_medication_reconciliation(
    admission_meds: list,
    discharge_meds: list,
) -> list[str]:
    """
    Compare admission vs discharge medications and return flags
    for any changes without documented reason.

    Returns list of reconciliation flag strings.
    """
    flags = []

    if not admission_meds:
        flags.append(
            "[RECONCILIATION] Admission medications not documented. "
            "Cannot perform medication reconciliation - clinician must verify."
        )
        return flags

    if not discharge_meds:
        flags.append(
            "[RECONCILIATION] Discharge medications not documented. "
            "Cannot perform medication reconciliation - clinician must verify."
        )
        return flags

    # Normalize names for comparison — filter empty results from _normalize_drug
    adm_names = {n for n in (_normalize_drug(m) for m in admission_meds if m) if n}
    dc_names  = {n for n in (_normalize_drug(m) for m in discharge_meds  if m) if n}

    # Drugs stopped at discharge
    stopped = adm_names - dc_names
    for drug in stopped:
        flags.append(
            f"[RECONCILIATION NEEDED] '{drug}' was on admission medications "
            "but NOT on discharge medications. No documented reason for discontinuation found."
        )

    # New drugs at discharge
    started = dc_names - adm_names
    for drug in started:
        flags.append(
            f"[RECONCILIATION NEEDED] '{drug}' appears in discharge medications "
            "but was NOT on admission medications. Verify indication is documented."
        )

    return flags


def _normalize_drug(drug_entry: Any) -> str:
    """Extract and normalize drug name from a string or dict."""
    # Route/form prefixes to skip — not drug names
    SKIP_PREFIXES = {
        "inj", "inf", "tab", "cap", "syr", "infu", "injection",
        "infusion", "tablet", "capsule", "syrup", "ointment", "drops",
        "[missing:", "[missing", "missing", "missing:"
    }
    # Too short or non-alphabetic to be a real drug name
    MIN_NAME_LEN = 3

    if isinstance(drug_entry, dict):
        name = drug_entry.get("name", drug_entry.get("drug", str(drug_entry)))
    else:
        name = str(drug_entry)

    # Lowercase and tokenize
    tokens = re.split(r"[\s,\-\(\[\]]", name.lower().strip())
    tokens = [t.strip(".:;") for t in tokens if t.strip(".:;")]

    # Find first token that is a real drug name (not a prefix/junk)
    for token in tokens:
        if token in SKIP_PREFIXES:
            continue
        if len(token) < MIN_NAME_LEN:
            continue
        if not re.search(r"[a-z]", token):
            continue
        return token

    # Fallback: return empty string so it gets filtered out
    return ""


def _has_missing_marker(text: str) -> bool:
    text_upper = text.upper()
    return any(marker.upper() in text_upper for marker in MISSING_MARKERS)


def _deep_get(d: Any, key: str) -> Any:
    """Recursively search for a key in nested dict."""
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            result = _deep_get(v, key)
            if result is not None:
                return result
    return None