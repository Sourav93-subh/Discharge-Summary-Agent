"""
PDF Text Extractor
==================
Extracts text from all patient source PDF pages using pdfplumber.
Handles scanned/handwritten pages gracefully by noting them as
"handwritten - manual review required" rather than crashing.

Also provides the pre-parsed content for Patient 2 (the uploaded file)
so the agent can run without re-processing.
"""

import os
import re
from pathlib import Path
from typing import Optional


def extract_pdf_text(pdf_path: str) -> str:
    """
    Extract all text from a PDF file.
    Returns extracted text string or an error description.
    """
    try:
        import pdfplumber
        text_parts = []
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages, 1):
                page_text = page.extract_text()
                if page_text and page_text.strip():
                    text_parts.append(f"--- Page {i} ---\n{page_text.strip()}")
                else:
                    text_parts.append(
                        f"--- Page {i} --- [Handwritten/Image page - text extraction limited]"
                    )
        return "\n\n".join(text_parts) if text_parts else "[Empty PDF]"
    except ImportError:
        return _fallback_extraction(pdf_path)
    except Exception as e:
        return f"[PDF extraction error: {e}]"


def _fallback_extraction(pdf_path: str) -> str:
    """Fallback if pdfplumber not available."""
    try:
        import subprocess
        result = subprocess.run(
            ["pdftotext", pdf_path, "-"],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout
        return f"[pdftotext failed: {result.stderr}]"
    except Exception as e:
        return f"[No PDF extraction available: {e}]"


def extract_all_pdfs(pdf_dir: str) -> dict[str, str]:
    """Extract text from all PDFs in a directory."""
    results = {}
    pdf_dir_path = Path(pdf_dir)
    if not pdf_dir_path.exists():
        return results
    for pdf_file in sorted(pdf_dir_path.glob("*.pdf")):
        print(f"  Extracting: {pdf_file.name}")
        results[pdf_file.name] = extract_pdf_text(str(pdf_file))
    return results


# ── Pre-parsed content for Patient 2 ──────────────────────────────────────────
# This captures the key clinical content read from the 71-page PDF
# so the agent can run immediately without re-OCR-ing handwritten pages.

PATIENT2_PREPARSED = {
    "discharge_summary_typed.pdf": """
--- DISCHARGE SUMMARY (Typed/Printed Section) ---

DIAGNOSIS:
1) ACUTE GASTROENTERITIS WITH DEHYDRATION  [PATIENT 2 - Document 1]
2) URINARY TRACT INFECTION

HISTORY: C/O Multiple episodes of loose stools, 2-3 episodes of vomiting,
fatigue since 3 days and fever since yesterday.
Initially she was treated at local clinic.

PAST HISTORY: K/C/O Thyroid disorder on treatment.

PHYSICAL EXAMINATION:
PR-89/min, BP-130/80 mmHg, RR-20/min, SPO2-98% at room air.
CNS-Conscious Oriented
CVS-S1S2(+)
RS-B/L NVBS(+)
PA-Soft, non tender

INVESTIGATIONS: Reports Enclosed

COURSE IN THE HOSPITAL:
Patient presented to us with above mentioned complaints. After evaluation, she
was admitted to ward. Initial investigations showed normal CBC. Serum
creatinine (1.65mg/dl) done was elevated. Serum electrolytes done showed low
serum sodium(128.00mnol/L). Urine routine done showed ketone bodies(+), 10-
12/hpf of pus cells, 15-20/hpf of epithelial cells with presence of bactreia hence
urine culture and sensitivity sent- report awaited. She was treated with IV fluids,
IV antibiotics, IV PPI's, IV antiemetics and other supportive measures. USG
abdomen and pelvis done showed Grade-I fatty liver changes and mildly
edematous part of ascending colon upto the hepatic flexure- could represent
colitis. Repeat Serum Creatinine(1.17mg/dl) done was normal. TSH and Free
T4 done were normal. Stool routine done showed 2-3/hpf of red blood cells,
plenty/hpf of pus cells. Patient was adviced to stay back for further
management but attenders not willing to the same, hence being discharged at
request with following advice.

CONDITION AT DISCHARGE: Hemodynamically stable

ADVICE ON DISCHARGE (Medications):
1. TAB. RACIPER 40MG - 1-0-0 - 7 DAYS (BEFORE FOOD)
2. TAB. EMESET 4MG - 1-1-1 - 3 DAYS
3. TAB. OFLOX TZ - 1-0-1 - 5 DAYS
4. TAB M STRONG - 1-0-0 - 15 DAYS
5. TAB. ZEDOTT - 1-1-1 - 3 DAYS
6. TAB. ENTRO - 1-0-1 - 3 DAYS
7. TAB. MEFTAL SPAS - 1 TAB SOS - 4 TABLETS
8. TAB. LOPIRAMIDE 2MG - 1-0-1 - 5 DAYS

FOLLOW-UP INSTRUCTIONS:
Urine culture and sensitivity sent - report awaited.
Review immediately in case of fever, loose stools, vomiting, fatigue.
Review on 09.03.2026. CBC
""",

    "er_observation_charts.pdf": """
--- ER OBSERVATION CHART (1) ---
Triage Category: Yellow
Diagnosis: DKA  [NOTE: ER chart diagnosis = DKA — CONFLICTS with typed discharge summary diagnosis of AGE+UTI. FLAG FOR CLINICIAN REVIEW]
Time of arrival/response: 6:14PM

VITAL PARAMETERS (at arrival):
Time: 6:14PM
Pulse: 116 b/min
BP: 87/50
Temp: 98°F
SaO2 on air: 96%
GCS: 15/15
RR: 22 b/min
Blood Glucose: 443 mg/dl
Pain score: 4/10

Procedures: IV Cannulization done in left hand 20g

Investigations ordered: CBC, Creatinine, SE, ABG, Urine(R), ECG
Report: Sent to lab / Received

--- ER OBSERVATION CHART (2) ---
IV Infusion: INF NS - 2 Bolus - Start 6:14PM End 9:00PM

Medication Administration:
- INJ PAN 40mg IV at 6:14PM
- INJ EMESET 4mg IV at 6:14PM

Patient advised admission to ward/ICU [SDICU checked]
""",

    "investigation_checklist.pdf": """
--- INVESTIGATION CHECKLIST ---
Date: 13/3/26  Time: 7PM
CBC - Inform [status noted]
S.Creat - [noted]
""",

    "investigations_lab.pdf": """
--- INVESTIGATIONS (1) ---

CLC (Complete Blood Count):
Date: 28/2/26    Date: 1/3/26
Hb: 10.4 g/dl    10.7 g/dl
TLC: 7820 cells/cmm    11560 cells/cmm
PLAT: 1.38 lakhs    1.60 lakhs (coming)

ROUTINE BIOCHEMISTRY:
Date: 28/2/26    Date: 1/3/26
CREATININE: 1.02 mg/dl    1.04 mg/dl

--- CLINICAL PATHOLOGY REPORT (Urine Routine - Report 1) ---
URINE PH: 5.5
COLOUR: PALE YELLOW
APPEARANCE: SLIGHTLY TURBID
SPECIFIC GRAVITY: 1.015
URINE ALBUMIN: PRESENT +
SUGAR: PRESENT 1.5%
KETONE BODIES: PRESENT +
BILE SALT: ABSENT
BILE PIGMENT: ABSENT
PUS CELLS: 4-5/hpf
EPITHELIAL CELLS: 1-2/hpf
RBC'S: 2-3/hpf
NITRITE: ABSENT
BACTERIA: ABSENT
Impression: AMORPHOUS URATES PRESENT

--- BIOCHEMISTRY REPORT ---
SERUM CREATININE: 0.85 mg/dL (Ref: 0.7-1.4)
RANDOM BLOOD SUGAR (RBS): 496.00 mg/dl (Ref: 80-140) [CRITICALLY HIGH]
SERUM ELECTROLYTES:
  S.SODIUM: 127.00 mmol/L (Ref: 135-150) [LOW]
  S.POTASSIUM (K+): 3.84 mmol/L (Ref: 3.5-5)
  S.CHLORIDE: 84.90 mmol/L (Ref: 90-108) [LOW]

--- ABG (Arterial Blood Gas) WITH LACTATE ---
pH: 7.39 (Ref: 7.35-7.45)
pCO2: 32.00 mmHg
pO2: 72 mmHg
Sodium [Na+]: 114 mmol/L (Ref: 136-146) [CRITICALLY LOW]
Potassium [K]: 2.65 mmol/L (Ref: 3.4-4.5) [LOW]
Chloride [Cl-]: 83 mmol/L (Ref: 98-107) [LOW]
cCALCIUM: 0.71 mmol/L (Ref: 1.15-1.33) [LOW]
HCT: 36%
HAEMOGLOBIN: 11.80 g/dL (Ref: 12-16) [SLIGHTLY LOW]
CHCO3: 19.20 mmol/L (Ref: 20-28) [LOW]
BE: -5.80 mmol/L
LACTATE: 0.80 mmol/L (Ref: 0.3-20)

--- HAEMATOLOGY REPORT (CBC - multiple dates) ---
Report 1:
HAEMOGLOBIN (HB): 12.0 gm/dl (Ref: 13.5-17.5) [LOW]
TOTAL COUNT: 6680 Cells/cumm (Ref: 4000-11000)
NEUTROPHILS: 79.1% (Ref: 35-66) [HIGH]
LYMPHOCYTES: 12.1%
PLATELET COUNT: 1.80 Lakhs/cumm
PCV: 35.9% [LOW]
MCV: 78.6 fl [LOW - microcytic]

Report 2 (later):
HAEMOGLOBIN (HB): 10.4 gm/dl [LOW]
TOTAL COUNT: 7820
NEUTROPHILS: 72.6% [HIGH]
MONOCYTES: 10.9% [HIGH]
PLATELET COUNT: 1.28 Lakhs/cumm
PCV: 32.1% [LOW]

Report 3 (13/3/26):
HAEMOGLOBIN (HB): 10.7 gm/dl [LOW]
TOTAL COUNT: 11560 [HIGH - leukocytosis]
NEUTROPHILS: 83.9% [HIGH - neutrophilia]
PLATELET COUNT: 1.60 Lakhs/cumm
PCV: 32.4% [LOW]

--- SEROLOGY ---
Mean Blood Glucose: 352.2 mg/dL [HIGH]
CRP (C-Reactive Protein): 80.23 mg/L [ELEVATED - significant inflammation]
Widal Test:
  Salmonella typhi "O": Positive 1:160 Dilutions [SIGNIFICANT]
  Salmonella typhi "H": Positive 1:80 Dilutions [SIGNIFICANT]
  Salmonella paratyphi "AH": Negative 1:20 Dilutions
  Salmonella paratyphi "BH": Negative 1:20 Dilutions

--- BIOCHEMISTRY: HbA1c ---
HbA1c: [value not clearly legible from document - MISSING]

--- BIOCHEMISTRY REPORT (Serum Creatinine follow-up) ---
SERUM CREATININE: 1.07 mg/dL (Ref: 0.7-1.4)

--- URINE ROUTINE (Report 2) ---
URINE PH: 5.5
COLOUR: YELLOW
APPEARANCE: TURBID
URINE ALBUMIN: PRESENT ++
SUGAR: PRESENT 1.0%
KETONE BODIES: PRESENT +++
BILE SALT: PRESENT
BILE PIGMENT: PRESENT
PUS CELLS: 3-4/hpf
RBC'S: 2-3/hpf
NITRITE: ABSENT
BACTERIA: ABSENT
Impression: GRANULAR CAST PRESENT
""",

    "imaging_reports.pdf": """
--- USG ABDOMEN & PELVIS (BEDSIDE) ---
Liver (17cm): enlarged, diffuse grade I fatty infiltration. No focal lesion. CBD not dilated.
Gall bladder: well distended, normal wall. Conglomerated calculus 13mm. No pericholecystic fat stranding.
Spleen (11cm span): normal.
Pancreas: normal.
Both kidneys: mildly bulky. Right 12.0cm, Left 12.3cm. No hydronephrosis. No calculi.
HRUSG: no significant mass/collection.
Urinary bladder: empty. Foley's bulb in situ.
Prostate: Suboptimal.
Minimal ascites. Minimal right pleural effusion with underlying subsegmental lung consolidation.

IMPRESSION:
- Mild hepatomegaly with grade I fatty infiltration
- Cholelithiasis without cholecystitis
- Mildly bulky bilateral kidneys. Suggested RFT correlation towards pyelonephritis
- Minimal ascites
- Minimal right pleural effusion with underlying subsegmental lung consolidation

--- CT KUB (PLAIN) ---
Clinical data: Uncontrolled T2DM

Kidneys: Bilateral perinephric fat plane stranding.
Both kidneys mildly bulky.
Right kidney: ~12.3 x 6.4 x 6.5 cm. No hydronephrosis. No calculus seen.
Left kidney: ~12.0 x 6.0 x 6.1 cm. No hydronephrosis. Tiny 1-2mm calculus in lower pole (496 HU).
Mild bilateral anterior pararenal, posterior pararenal and lateral conal fascial thickening noted.
Urinary bladder: partially distended. Foley's bulb in situ.
Liver: enlarged (20.0 cm).
Conglomerated calculus in neck of gall bladder, measuring ~1.4 cm.
Minimal ascites.
Bilateral mild pleural effusion with underlying subsegmental lung consolidation noted.

IMPRESSION:
- Both kidneys mildly bulky with perinephric fat plane stranding and fascial thickening
  → Features likely suggestive of ACUTE PYELONEPHRITIS. Suggested contrast study for further evaluation.
- Tiny left renal calyceal calculus
- Hepatomegaly
- Cholelithiasis without cholecystitis
- Minimal ascites
- Bilateral mild pleural effusion with underlying subsegmental lung consolidation

--- URINE CULTURE AND SENSITIVITY ---
REPORT: NO SIGNIFICANT BACTERIURIA
Colony count: Less Than 10,000 CFU/ML
[NOTE: Urine C/S negative despite clinical features suggesting UTI/pyelonephritis — flag for clinician review]
""",

    "echo_ecg.pdf": """
--- ADULT TRANS-THORACIC ECHO REPORT ---
FINDINGS:
LEFT ATRIUM: Normal
RIGHT ATRIUM: Normal
MITRAL VALVE: Normal
TRICUSPID VALVE: Normal
LEFT VENTRICLE: Normal
RIGHT VENTRICLE: Normal
INTERATRIAL SEPTUM: Intact
INTERVENTRICULAR SEPTUM: Intact
AORTIC VALVE: Normal
PULMONARY VALVE: Normal
PDA: No
PERICARDIUM: No Pericardial Effusion
THROMBUS/VEGETATION: Nil

DOPPLER:
MITRAL: E&A-FUSED
TRICUSPID: 0.6 m/sec, TR Gradient -28mmHg — MR-Trivial, TR-Mild
AORTIC: 1.4m/sec, 7mmHg — AR-Trivial
PULMONARY: 0.8 m/sec, 2mmHg

M MODE:
AO: 22mm, LA: 28mm
LVIDd: 38mm, LVIDs: 25mm, IVSd: 10mm, PWd: 10mm
LVEF: 60%, FS: 30%, TAPSE: 18mm

OTHER: Sinus Tachycardia (HR-149bpm), IVC 12/6mm Normal Collapsing

FINAL DIAGNOSIS:
- NO DEFINITE RWMA
- NORMAL LV SYSTOLIC FUNCTION
- LVEF-60%
- AR/MR-TRIVIAL
- TR-MILD
- NO CLOT/VEGETATION
""",

    "nursing_documentation.pdf": """
--- NURSING DOCUMENTATION (27/2/26 - 8PM to 8AM) ---
8:15PM: Patient handed over from Evening duty Staff to Night duty Staff.
- Patient side rounds done.
- Patient Conscious and Oriented.
- Patient IV cannula present.
- Patient Foley's catheter present.
- Patient IVF 150ml/hr on flow.
- Patient 2nd hourly GRBS monitoring present.
- Vital signs monitored: Temp 98°F, BP 110/54mmHg, HR 85 bt/min, RR 23 b/min, SpO2 98%
9PM: Patient CT KUB plain, Foley's catheter clamped as per Dr. advice.
- Patient orally soft diet taken.
10PM: Patient had one episode of chills and Tachycardia. Informed to Dr. and advice given.
  Inj Tramadol 2ml + 3ml NS = 5ml, 3ml IV as per advice given.
11PM: Patient CT KUB cancelled due to Night duty time/patient condition.
12AM: Patient had fever spike Temp 103°F. Informed to Dr. and advice Inj PCT 1gm as per advice given.
1AM: Patient has settled.
3AM: Patient had a good sleep.
5AM: Patient bed bath given, comfortable position given.
- Patient bowel opened.
6AM: Patient IV medication:
  Inj Emeset 4mg, Inj PAN 4mg, Inj Meropenem 1gm, Inj HappyNerve Plus given.

--- NURSING DOCUMENTATION (28/2/26 - 8AM to 2PM) ---
9AM: Patient charge hand over taken from Night duty Staff to Monitor duty Staff.
- Patient side rounds done.
- Patient vital signs checked and recorded.
  BP: 120/80, SpO2: 98%, HR: 65 b/m, RR: 20 b/m
- Patient IV Cannula present, Foley catheter present, ILo monitor.
- Patient comfortable position.
- Patient CT KUD is Done. Jely is Done.
- Patient IVF fluids 180ml per hour ongoing.
- Patient seen by Dr chemcash sig. Add To Shi to ward.

11AM: Patient seen by Dr Sir/Dr.
  To 'CBC' Sr Creatin Tm.
  Patient slip to ward, urine opening.
- Patient seen by Dr Sir. C.S.O.T (CT KUD super).
- Patient slip to ward due. Patient BJ Lantus 10 units given.
- Patient IV medication given as per drug chart.
- Patient all super hand over given to ward staff.
- Patient GRBS is checked and recorded 2 hrs.

2PM: Patient charge hand over given to SRICU Staff to ward Staff.

--- NURSING DOCUMENTATION (28/2/26) ---
11AM: Patient seen by Dr Sir/Dr. To 'CBC' Sr Cream Tm.
  Patient slip to word, urine opening.
  Patient seen by Dr Sir New TO. C.S.O.T. (CT KUD super).
  Patient slip to ward due. Patient Bj Lantus 10 units given.
  Patient IV medication given as per drug chart.
  Patient all super hand over given to ward staff.
  Patient GRBS is checked and recorded 2 hrs.
2PM: Patient charge hand over given to SRICU Staff to ward Staff.

--- NURSING DOCUMENTATION (28/2/26 continued) ---
8PM: Patient received to SDICU to 1st floor elite.
  Patient said rounds done. Patient conscious and oriented.
  IV Cannula and IV band potent. Dr.
5:30PM: Easy suretly done - advise CT GRBS 8th hourly.
  PIC Remove Tiny. CBC Sr Creact Tiny.
  Patient change hand over given to night duty staffs.
8PM: Patient charge hand over taken from evening duty staff.
  Patient conscious and oriented.
  Patient IV cannula and old band potent.
4PM: Patient vitals checked and recorded to monitoring chart.

--- NURSES NOTES (26/2/26) ---
Date of Admission: 26/2/26. Known Drug Allergies: Not Known.
- Patient received to casualty.
- Patient complaints: Fever and general weakness.
- Patient conscious and oriented.
- Patient checked vital signs and recorded in ER chart.
- Patient seen by Dr.
- Patient IV cannulation done 20g (R) hand.
- Patient IV medications given.
- Patient blood investigations sent to lab, collect all reports.
- Patient ECG done.
- Patient moved to bed position.
- Patient case and blood reports informed to Dr. Shunya Sampaeds.
- Patient Admission to HDU.
- Patient hand out to 3rd floor HDU Evening Staff.

--- NURSING NOTES (28/2/26) ---
Known Drug Allergies: Not Known.
28/2/26 up: Patient received to SDICU to 1st floor elite. Patient said rounds done.
  Patient conscious and oriented.
  IV Cannula and IV band potent. Dr.
5:30PM: Easy suretly done - advise CT GRBS 8th hourly. PIC Remove Tiny, CBC Sr Creact Tiny.
  Patient change hand over given to night duty staffs.
8PM: Patient charge hand over taken. Patient conscious and oriented.
  Patient IV Cannula and old band potent.
4PM: Patient vitals checked and recorded to monitoring chart.

--- NURSES NOTES (28/2/26 continued) ---
Known Drug Allergies: Not Known.
10PM: Patient oral medicine given as per drug chart.
11PM: Patient Temp 100°F. Inform mr Palassib Sir to advice. 
  Inj Sumol 1gm SOS stay.
1/3/26 12AM: Patient side rounds done. No any fresh complaints.
2AM: Patient side rounds done. Patient slept well.
5AM: Patient side bed meeting done.
6AM: Patient oral medication given as per drug chart.
7AM: Patient CBC, S.creat send to lab report due.
7:45AM: Patient RCS Second.
8AM: Patient change hand over given to morning duty staff.

--- NURSES NOTES (1/3/26) ---
Known Drug Allergies: No.
7PM: Patient chief complaints on leg pain, inform to duty doctor. Advice for Sumol.
  Inj BJ Eyron.
8PM: Patient hand over given to Night duty staff.
8PM: Patients charge hand over taken from evening duty staff.
  Patient conscious and oriented.
  Patient IV Cannula and old band present.
9PM: Patient vitals checked and recorded to monitoring chart.
10PM: Patient oral medication given as per drug chart.
9/1/3/26 12AM: Patient side rounds done. No any fresh complaints.
2AM: Patient side rounds done. Patient slept well.
5AM: Patient side bed meeting done.
6AM: Patient oral medication given as per drug chart.
7AM: Patient CBC, S.creat send to lab report due.

--- NURSES NOTES (2/3/26) ---
Known Drug Allergies: Not Known.
2PM: Patient for send to discharge summary and billing.
  Pile received to summary and billing.
3PM: Advise medication explain. Results education given.
  OPD file original summary. All original reports sent to patient attenders.
3PM: BP band removed. IV cannula not removed.
  IV discharge beads. IV medication advised. Billing clears and clears. Ship received.
4PM: Patient got discharge.
""",

    "procedure_chart.pdf": """
--- PROCEDURE CHART ---
Weight: 71 Kg. Department: Internal Medicine.

Dates: 26/2/26, 27/2/26, 28/2/26, 1/3/26, 2/3/26

IV Cannulization:
  26/2/26: Yes (18G)
  27/2/26: Yes (16G)
  28/2/26: Yes (18G)
  1/3/26: Left (8G)
  2/3/26: Right (21?)

Foley's Catheterisation:
  26/2/26: Yes (16F)
  27/2/26: Yes (16G)
  28/2/26: Yes (16F)
  1/3/26: Remove
  2/3/26: -

Urine C/S: 27/2/26 Yes
Blood C/S: 27/2/26 Yes

PB Sets & Vein O Line:
  26/2/26: Yes (100ml)
  27/2/26: Yes
  28/2/26: Yes
  1/3/26: 2001
  2/3/26: Death

Oxygen: 26/2/26 Yes

USG/ECHO: 27/2/26 Yes
""",

    "icu_charts.pdf": """
--- ICU CHART (Date: 26/2/26) ---
ICU Care Plan:
- Observation to ICU
- Foley the program
- GRBS hourly 4 each
- TP monitoring
- Cathway program
- Other results in the chart
- Tegan SOS
- If shift to ward out

Medications on ICU chart (26/2/26):
INJ MEROPENEM (dose illegible) IV
INJ PANTOPAK 40mg IV
INJ EMESET 4mg IV
INJ SUMOL 1g IV
INJ HAPPY NERVE PLUS (dose illegible) IV
INJ LANTUS 10U sc/100 ml/100 ml [insulin glargine]
INJ H.ACTRAPID (dose illegible) sc
TAB DOLO 650mg PO

--- ICU CHART (Date: 26/2/26, second sheet) ---
Diagnosis: 1AFF [possibly AFI/DKA - unclear]
UNCONTROLLED T2 DM

ICU Care Plan:
- Obs to Chandam
- Oral diet
- GRBS hourly & call
- TP monitoring
- Adulator
- If shift to ward by evening
- Blood/Urine C/S

Blood glucose on chart:
Multiple readings in range 267-443 mg/dL initially, trending down with insulin.

--- ICU CHART (Date: 26/2/26, third sheet) ---
Diagnosis: AFI, Uncontrolled T2DM

ICU Care Plan:
- Observation to SICU
- Inj H Actrapid Insulin Infusion at some rate.
- Infuse NS/RL if GRBS >200mg/dl
- DNS N AKS <200mg/dl @ 15ml/hr
- TC taxation
- Inj Noradrenalin Infusion see AKG at 60mg
- Vitals & ILo monitoring
- Physician review
- Inform SOS
- Updated family
- Progress and shift to MICU explained to relatives.
""",

    "drug_charts.pdf": """
--- DRUG CHART (1) ---
Allergies: Not Known
Diagnosis: T2DM, AFI
Weight: 71 Kg

Regular Prescriptions:
1. INJ MEROPENEM 1gm IV TDS (1-1-1) — from 28/2/26, given 28/2, 1/3, 2/3/26
2. INJ PAN 40mg IV OD — from 28/2/26
3. INJ EMESET 4mg IV TDS — from 28/2/26
4. INJ SUMOL 1gm IV SOS — from 28/2/26
5. INJ HAPPY NERVE PLUS 1 amp IV OD — from 28/2/26 to 1/3/26
6. INJ LANTUS 10U sc OD — from 28/2/26
7. TAB DOLO 650mg PO TDS — from 28/2/26
8. BJ80 SEP Ger (dose/route unclear) — 1/3 to 2/3/26 [MEDICATION NOTE UNCLEAR - MISSING DETAILS]

--- DRUG CHART (2) ---
Allergies: Not Known
Diagnosis: DKA, T2DM
Weight: 71 Kg

1. INJ SUMOL 1gm IV SOS — from 28/2/26
2. INJ HAPPYNERVE PLUS 1 amp IV OD (0-1-0) — from 28/2/26
3. INJ H.ACTRAPID sc TDS — from 28/2/26 (dose sliding scale per GRBS)
4. INJ LANTUS 10U sc OD — from 28/2/26
5. TAB DOLO 650mg PO TDS — from 28/2/26

INTRAVENOUS FLUIDS:
- NS/RL @ 150ml/hr — from 26/2/26 1PM
- Orally soft diet from 26/2/26 1PM

--- CONSULTATION SHEETS ---

Consultation 1 (27/2/26, 11:30AM) — CSIB Dr:
  Care of uncontrolled T2 DM, AKI. UC: fair.
  O/E: BP 110/70mmHg, PR 116 bpm, SpO2 94%, PA Soft.
  CNS: Conscious, Oriented. CVS: S1S2(+). RS: B/L AE(+).
  Advice: USG abd & pelvis stat. GRBS 2nd hrly. CBC, S.Creat, Urine routine @ 3PM.
  S.Nat. Shift to ward by evening.

Consultation 2 (27/2/26) — 2D Echo:
  Sinus tachycardia @ HR 149bpm. Normal LV systolic function.
  No definite RWMA. LVEF-60%. AR-Trivial, NOAS. MR-Trivial. TR-Mild.
  No PAH (RVSP 26 mmHg). IVC 12/6mm normal collapsing. No clot/pericardial effusion.

Consultation 3 (27/2/26, 6:20PM) — CSIB Dr (Nephrology?):
  USG s/o pyelonephritis.
  BP 96/60 mmHg, HR 116 bpm, SpO2 99%-2O2, CNS Conscious, CVS S1S2(+), RS B/L NVBI(+).
  PA Soft, Diffuse tender.
  Advice: CT KUB, Urologist opinion, CBC, Sr Creat TIM, Rx as per chart.

Consultation 4 (28/2/26, 11:40AM) — CSIB Dr:
  Care details reviewed. UC: fair.
  O/E: BP 110/70mmHg, PR 114 bpm, SpO2 96.1%, PA Soft.
  Advice: Urologist opinion, CBC, S.Creat Tlm. Shift to ward. Rx as per chart.

Consultation 5 (28/2/26, 11:45AM) — SB Dr (Urology):
  Thanks for reference. History noted. Reports noted. CT-KUB (Films) noted.
  Reassured. Continue same treatment.

Consultation 6 (28/2/26, 5:34PM) — CSIB Dr:
  Case of AFI, DKA, Uncontrolled T2DM, BL pyelonephritis.
  C/o Dryness of mouth. Febrile @ 4PM — 102.2°F.
  O/E: BP 130/60mmHg, HR 135 b/m, SpO2 91% @RA, PA Soft.
  CNS Conscious, oriented. CVS S1S2(+). RS B/L AE(+).
  Advice: CBC, S.Creat @ 7/M. GRBS 297. FC remove soon. 8th hrly GRBS monitoring.

Consultation 7 (1/3/26, 11:30AM) — C1 By Dr:
  Care reviewed. Pt in stable. 1 episode of chills yesterday night.
  No fever spike now. Symptomatically better now.
  BP 110/70, PR 80bpm, SpO2 38.6% @RA. Advice CST.
  [NOTE: SpO2 38.6% is clinically implausible — likely transcription error. FLAG FOR CLINICIAN REVIEW]

Consultation 8 (02/03/2026, 11:25AM) — C/S/B Dr:
  Case of AFI, DKA, Uncontrolled T2DM, B/L pyelonephritis.
  O/E: BP 170/80mmHg, HR 110 b/m, SpO2 97%.
  Advice: Ortho opinion, Discharge on Request (Evening), Diet counselling.

Consultation 9 (2/3/26, 11:56AM) — C/S/B Dr (Orthopaedics):
  C/o pain (+) hip region. H/o (R) tibia operated 3yrs back.
  Tenderness (+), Range of movement painful and restricted.
  Advice: X-ray Pelvis B/L hips AP view. Xray shows # united well.
  Rx: ? Synovitis. T. Ultracet 1-01 x 5day. T. Etoshine. Continue Current Medication.

Consultation 10 (2/3/26, 1PM) — C(S/B Dietician):
  Case of AFI/DKA, BL pyelonephritis, Uncontrolled T2DM on AHD.
  Diet counselling done and diet chart issued.
  Advice: Strict diet modification. Allow low GI foods. Include fiber rich foods.
""",

    "diabetes_monitoring.pdf": """
--- DIABETES HOSPITAL MONITORING CHART ---

Date: 28/2/26
BS: BL 267, BD 380 (mg/dl)
Insulin dose: BL 16U, BD 80U [Note: 80U insulin dose is very high - flag for clinician review]

Date: 1/3/26
BS: BBF 265, BL 178, BD 270 mg/dl
Insulin dose: BBF 22U (H.A.), BL 12IU (Bi Lantus), BD 12IU

Date: 2/3/26
BS: BBF 217, BL 167 mg/dl
Insulin dose: BBF 18U (H.A.), BL 12EU (Ins Lantus)
""",

    "nursing_assessment.pdf": """
--- NURSING ASSESSMENT ON ADMISSION ---
Date & Time: 26/2/26 @ 6:14PM
General Consent Signed: Yes

Vital Signs: Temp 98°F, Pulse 116b/Min, Resp 22b/Min, BP 87/50
Height: [not documented]
Weight: 71 Kg
Blood Group: [not documented]
SPO2: 98%
GRBS: 443

Complaints during admission: Fever, General Weakness since 3 days.

Neurological: Oriented: Yes. Speech: Clear. Level of Consciousness: Conscious.
  Visual Impairment: None. Extremity Strength: Equal.
  Pupils: Equal/Reactive.
  Pain: Yes. Location: Body.

Airway/Breathing: Clear. Dyspnea: Absent. Cough: Yes. Sputum: Yes.
  Wheezing: No.

Circulation: Edema: Absent. Capillary refill <3 secs.
Skin: Colour Fresh/Pink. Turgor: Good. Mucous membrane: Intact. Condition: Pink.
Gastrointestinal: Loss of Appetite: Yes. Nausea/Vomiting/Diarrhoea.
  Abdomen: Soft. Swallowing: No difficulty.
Genitourinary: Dysuria: Yes. Hematuria: No. Incontinence: No.

Any Drug Allergy: NOT KNOWN.

--- NURSES NOTES ---
Date of Admission: 26/2/26. Known Drug Allergies: Not Known.
""",

    "monitoring_chart.pdf": """
--- MONITORING CHART ---
Dates: 28/2/26 through 2/3/26

28/2/26:
4PM:  Temp 102.2°F, HR 135, RR 26, SpO2 87%, BP 130/70
7PM:  Temp 98.6°F, HR 120, RR 21, SpO2 86+, BP 130/80
9PM:  Temp 98.4°F, HR 110, RR 20, SpO2 90%, BP 120/80
11PM: Temp 103°F, HR 120, RR 21, SpO2 89%,  BP 130/80

1/3/26:
12AM: Temp 98.6°F, HR 110, RR 30, SpO2 89%
2AM:  Temp 98.4°F, HR 112, RR 21, SpO2 90%
7AM:  Temp 98.6°F, HR 110, RR 20, SpO2 90%
9AM:  Temp 97.2°F, HR 100, RR 24, SpO2 93%
12PM: Temp 97.4°F, HR 98, RR 24, SpO2 95%
2PM:  Temp 97.2°F, HR 100, RR 20, SpO2 96%
4PM:  Temp 98.2°F, HR 100, RR 20, SpO2 97%
6:43PM: Temp 99.1°F, HR 110, RR 22, SpO2 98%
9PM:  Temp 98.6°F, HR 110, RR 21, SpO2 96%

2/3/26:
12PM: Temp 98.6°F, HR 116, RR 20, SpO2 96+
3AM:  Temp 103°F, HR 100, RR 21, SpO2 93%
7AM:  Temp 98.6°F, HR 110, RR 20, SpO2 96+
10AM: Temp 97.6°F, HR 100, RR 20, SpO2 94%
12PM: Temp 98.7°F, HR 110, RR 20, SpO2 96%
2PM:  Temp 97.2°F, HR 100, RR 20, SpO2 97%

[NOTE: Multiple SpO2 readings in 86-90% range on 28/2/26 to 1/3/26 — FLAGGED: hypoxia documented]
""",

    "cauti_chart.pdf": """
--- CAUTI (Catheter Associated Urinary Tract Infection) Chart ---
Date of Insertion: 26/2/26 (Time ~6PM)
Inserted By: Mehanu [staff name]
Catheter in situ: Yes for multiple days (26/2, 27/2, 28/2, 1/3, 2/3)
Routine meatal hygiene: performed
All CAUTI precautions documented as followed.
""",

    "bed_sores.pdf": """
--- BED SORES ASSESSMENTS ---
26/2/26 (8PM to 8AM): No bed sores
27/2/26 (8AM to 2PM): No bed sores  
27/2/26 (2PM to 8PM): No pressure sores
28/2/26 (8AM to 2PM): No bed sores
""",

    "intake_output.pdf": """
--- INTAKE/OUTPUT CHART (28/2/26) ---
IV Fluids intake: NS @ 150ml/hr multiple times
Oral: Hot food 300ml at 10PM
Total Intake: ~13,350ml [likely 1350ml - transcription uncertain]
Total Output (urine): ~1325ml

--- INTAKE/OUTPUT CHART (1/3/26) ---
Oral: H2O 200ml at 9PM, H2O 100ml at 1PM, H2O 150ml at 3PM
IVF: Inj 100ml at 6PM
Total Intake ~750ml
Total Output (stray): ~1250ml [via Foley catheter, removed 7AM - "F/C removed"]

--- INTAKE/OUTPUT CHART (2/3/26) ---
Oral: H2O 150ml at 9AM, H2O 50ml at 12PM, H2O 700ml at 2PM
Output (urine Foley): 200ml at 10AM, 250ml at 1PM
"""
}


def get_patient2_content() -> dict[str, str]:
    """Return pre-parsed content for Patient 2."""
    return PATIENT2_PREPARSED


def get_patient2_files() -> list[str]:
    """Return list of logical file names for Patient 2."""
    return list(PATIENT2_PREPARSED.keys())