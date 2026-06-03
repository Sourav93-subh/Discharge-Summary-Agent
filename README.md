<div align="center">

# 🏥 Discharge Summary Agent

### Agentic AI for Clinically-Safe Discharge Summaries

[![Python](https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Gemini](https://img.shields.io/badge/Gemini-2.0_Flash-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Part_1_Complete-success?style=for-the-badge)]()

> **Reads messy, real-world hospital source notes → produces a structured, flagged discharge summary draft → never invents a single clinical fact.**

Built for the **Dscribe (Unriddle Technologies) AI Engineer Take-Home Assignment**.

<br/>

[Features](#-features) • [Quick Start](#-quick-start) • [How It Works](#-how-it-works) • [Results](#-patient-2-results) • [Structure](#-project-structure)

</div>

---

<br/>

## ✨ Features

<table>
<tr>
<td width="50%">

### 🧠 Real Agent Loop
Plans, uses tools, and re-plans based on what it reads. Hard iteration cap (20 steps) prevents runaway execution.

### 🛡️ No-Fabrication Guardrail
Three independent layers ensure zero invented clinical facts. Missing data is always marked `[MISSING]`, never guessed.

### ⚡ Conflict Detection
When two source documents disagree, the conflict is surfaced explicitly — the agent never silently picks one.

</td>
<td width="50%">

### 💊 Medication Reconciliation
Compares admission vs discharge medications. Flags every unexplained change, addition, or omission.

### 🔍 Drug Interaction Check
Automatically checks prescribed medications for known interactions and escalates HIGH severity findings.

### 📊 Full Observability
Every reasoning step, tool call, input, and result is logged in a human-readable trace file.

</td>
</tr>
</table>

---

<br/>

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install google-genai pdfplumber
```

### 2. Set your Gemini API key
```bash
export GEMINI_API_KEY=your-key-here
```

### 3. Run
```bash
# Live Gemini extraction
python3 run.py --patient-id PATIENT_2

# No API key? Use fallback mode
python3 run.py --no-llm --patient-id PATIENT_2

# Your own PDF folder
python3 run.py --patient-id P001 --pdf-dir ./data/P001/
```

### 4. Find your outputs
```
outputs/PATIENT_2_discharge_summary.md    ← Human-readable report
outputs/PATIENT_2_discharge_summary.json  ← Full structured data + trace
traces/PATIENT_2_trace.txt                ← Step-by-step agent trace
```

> **Free tier note:** If you hit a quota error, change `MODEL = "gemini-1.5-flash"` in `src/llm.py`

---

<br/>

## 🔬 How It Works

### The Agent Loop

```
┌──────────────────────────────────────────────────────────────────┐
│                                                                  │
│   📄 INGEST          🧠 EXTRACT          🔍 VALIDATE            │
│   Source PDFs   →    Clinical Facts  →   Guardrails             │
│                           │                    │                 │
│                           ▼                    ▼                 │
│   💊 RECONCILE       ⚠️  FLAG           📋 COMPOSE              │
│   Medications    →   Conflicts      →   Draft Summary           │
│                                                                  │
│                    Hard cap: 20 iterations                       │
└──────────────────────────────────────────────────────────────────┘
```

Each step emits a readable trace:
```
┌─ Step 2 ──────────────────────────────────────────────────────────
│ Status   : OK
│ Tool     : call_llm
│ Reasoning: Extracting structured clinical facts. No-fabrication enforced.
│ Result   : 34 fields extracted from 16 source documents.
└───────────────────────────────────────────────────────────────────
```

### Tools the Agent Can Use

| Tool | What It Does |
|------|-------------|
| `extract_pdf` | Pull text from any source PDF |
| `check_drug_interaction` | Flag dangerous drug combinations |
| `flag_for_review` | Escalate safety concerns with severity level |
| `update_facts` | Write verified clinical facts into agent state |
| `compose_summary` | Trigger final structured summary composition |
| `done` | Cleanly terminate the loop |

### The No-Fabrication Guardrail — 3 Layers

```
Layer 1: System Prompt
  └── Gemini instructed with absolute rules at every single call

Layer 2: Marker Enforcement
  └── [MISSING] · [PENDING] · [CONFLICT: ...] for all uncertain fields

Layer 3: Post-hoc Validation (guardrails.py)
  └── Scans composed summary for fields that slip through without markers
```

### Failure Handling

| Failure Type | Response |
|-------------|----------|
| Tool throws exception | Retry up to 3× with exponential backoff |
| LLM call fails | Fall back to pre-extracted facts, continue |
| Iteration cap hit | Compose from accumulated state, add warning flag |
| Conflicting documents | Surface conflict explicitly, never resolve silently |
| Missing data | Mark `[MISSING]`, add to missing_fields list |

---

<br/>

## 📊 Patient 2 Results

Processed **16 source documents** across **71 pages** of real-world messy clinical notes.

<table>
<tr>
<th>Metric</th>
<th>Count</th>
</tr>
<tr><td>🚩 Clinician Flags Raised</td><td><b>21</b></td></tr>
<tr><td>⚔️ Document Conflicts Detected</td><td><b>4</b></td></tr>
<tr><td>⏳ Pending / Missing Results</td><td><b>6</b></td></tr>
<tr><td>💊 Medication Reconciliation Flags</td><td><b>5</b></td></tr>
<tr><td>📄 Source Documents Processed</td><td><b>16</b></td></tr>
</table>

### Critical Findings Surfaced

```
🔴  DIAGNOSIS CONFLICT
    ER chart says "DKA" · Discharge summary says "AGE + UTI"
    Consultation notes say "AFI + DKA + T2DM + Bilateral Pyelonephritis"
    → Agent flagged all three. Clinician must reconcile.

🔴  INSULIN MISSING FROM DISCHARGE MEDICATIONS
    Patient has uncontrolled T2DM (HbA1c 13.9%)
    No insulin or antidiabetic on discharge script
    → Flagged as critical safety gap.

🔴  DISCHARGED AGAINST MEDICAL ADVICE
    WBC 11,560 + neutrophilia 83.9% + CRP 80.23 mg/L at discharge
    → Active infection present. DAMA consent flagged.

🔴  SODIUM VALUE CONFLICT
    Typed summary: 128 mmol/L · ABG report: 114 mmol/L
    14 mmol/L difference — clinically significant
    → Both values preserved, conflict surfaced.

🟡  BLOOD CULTURE RESULT MISSING
    Sent 27/2/26. Not found in any source document.

🟡  DUPLICATE ANTIEMETIC PRESCRIBED
    TAB Emeset + TAB Zedott = both ondansetron
    → Possible prescribing error flagged.

🟡  IMPLAUSIBLE SpO2 VALUE
    Consultation note records SpO2 = 38.6%
    → Likely transcription error, flagged for correction.
```

---

<br/>

## 🗂️ Project Structure

```
discharge_agent/
│
├── 📄 run.py                      Entry point — main runner
│
├── 📁 src/
│   ├── 🤖 agent.py                Core agent loop (plan → tool → re-plan)
│   ├── 🔧 tools.py                Tool registry with retry logic
│   ├── 💬 llm.py                  Gemini API caller (google-genai v2)
│   ├── 📡 trace.py                Step-level observability & readable trace
│   ├── 🛡️  guardrails.py          No-fabrication validator + med reconciliation
│   └── 📑 pdf_extractor.py        PDF text extraction + pre-parsed Patient 2
│
├── 📁 outputs/
│   ├── PATIENT_2_discharge_summary.json
│   └── PATIENT_2_discharge_summary.md
│
├── 📁 traces/
│   └── PATIENT_2_trace.txt
│
└── 📄 README.md
```

---

<br/>

## 📋 Output Structure

Every generated summary follows this schema:

```
DISCHARGE_SUMMARY_DRAFT
├── HEADER                 Patient name · MRN · Dates · Department
├── DIAGNOSES              Principal + secondary diagnoses
├── ALLERGIES
├── HISTORY                Present illness + past history
├── ADMISSION_VITALS       BP · HR · Temp · SpO2 · RR · GRBS
├── INVESTIGATIONS         Labs · Imaging · ECG/Echo
├── HOSPITAL_COURSE        Full narrative paragraph
├── PROCEDURES             All procedures performed
├── MEDICATIONS
│   ├── admission_medications
│   ├── discharge_medications
│   ├── medication_changes        What changed and why
│   └── reconciliation_flags      ⚠️ Unexplained changes
├── DISCHARGE_CONDITION
├── FOLLOW_UP_INSTRUCTIONS
├── PENDING_RESULTS        ← Never left blank if results outstanding
├── CLINICIAN_FLAGS        ← All safety flags, conflicts, drug issues
├── CONFLICTS_DETECTED     ← Document-level disagreements
└── MISSING_FIELDS         ← Fields that could not be sourced
```

---

<br/>

## ⚙️ Configuration

| Setting | Location | Default | Description |
|---------|----------|---------|-------------|
| `GEMINI_API_KEY` | Environment | — | Your Google Gemini API key |
| `MODEL` | `src/llm.py` | `gemini-2.0-flash` | Change to `gemini-1.5-flash` for free tier |
| `MAX_ITERATIONS` | `src/agent.py` | `20` | Hard cap on agent loop steps |
| `MAX_RETRIES` | `src/llm.py` | `3` | LLM retry attempts before fallback |

---

<br/>

## 🔮 Part 2 — Learning from Doctor Edits (Design)

> Not implemented due to time constraints. Design below.

**Reward Signal**
```
reward = (1 - normalized_edit_distance) - α × (missing_fields / total_fields)
```
Penalizing missing fields prevents the agent gaming the metric by becoming vaguer.

**Simulated Reviewer**
A Gemini-based "doctor" with a hidden, consistent editing policy generates `(draft, edited)` pairs — no real clinicians needed in the loop.

**Learning Mechanism**
Contextual bandit over prompt template strategies. Each arm = different summary style. Epsilon-greedy selection after 10+ examples. Cold start = uniform random.

**Safety Guarantee**
The learning loop cannot degrade Part 1 guardrails — reward function explicitly penalizes missing fields, so vagueness is never rewarded.

---

<br/>

## ⚠️ Limitations

- **Handwritten OCR** — Many source pages are handwritten. Pre-parsed content was manually transcribed. Production needs medical-grade OCR.
- **Mock drug DB** — Interaction checker covers a handful of pairs. Production would use DrugBank / RxNorm.
- **Single patient tested** — Only Patient 2 has been run end-to-end.
- **Part 2 not implemented** — Learning loop is design-only.

---

<br/>

<div align="center">

**Built with Python 3.13 · Google Gemini API · Zero external agent frameworks**

*All patient data used is synthetic. This system always produces drafts — never auto-finalized clinical documents.*

</div>
