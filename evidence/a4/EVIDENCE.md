# Assignment 4 evidence (facts for Q1, Q2 and the appendix)

These runs were made in Claude's workspace (Linux, Python 3.13, pinned requirements).
Rerun them on your own laptop and use your own output and response times in the report.

## Test ID mapping
Assumption: TC-01 to TC-39 are the 39 planned tests in A3 Tables 6-10, in order.
Where the executed test used slightly different values from the plan, the executed values count.

| A4 ID | A3 plan ID | Executed pytest | V1 | V2, A3 tests unchanged |
|---|---|---|---|---|
| TC-01 | P-UT-01 | UT_01 | Pass | Pass |
| TC-02 | P-UT-02 | UT_02 | Pass | Pass |
| TC-03 | P-UT-03 | UT_03 | Pass | Pass |
| TC-04 | P-UT-04 | UT_08 (LeadDays) | Pass | Pass |
| TC-05 | P-UT-05 | UT_08 (Weekday) | Pass | Pass |
| TC-06 | P-UT-06 | UT_05, UT_06 | Pass | Pass |
| TC-07 | P-UT-07 | UT_08 (PriorAppointments) | Pass | Pass |
| TC-08 | P-UT-08 | UT_07 | Pass | Pass |
| TC-09 | P-UT-09 | UT_04 | Pass | Pass |
| TC-10 | P-UT-10 | UT_09 | Pass | **Fail** |
| TC-11 | P-UT-11 | UT_10 | Pass | **Fail** |
| TC-12 | P-UT-12 | UT_11 | Pass | Pass |
| TC-13 | P-IT-01 | IT_01 | Pass | Pass |
| TC-14 | P-IT-02 | IT_06 (0.10 and 0.25) | Pass | **Fail** |
| TC-15 | P-IT-03 | IT_04 | Pass | Pass |
| TC-16 | P-IT-04 | IT_03 | Pass | Pass |
| TC-17 | P-IT-05 | IT_06 (0.72) | Pass | Pass |
| TC-18 | P-IT-06 | IT_07 | Pass | Pass |
| TC-19 | P-IT-07 | IT_08 | Pass | Pass |
| TC-20 | P-IT-08 | IT_09 | Pass | Pass |
| TC-21, TC-22 | P-IT-09, P-IT-10 | IT_10 | Pass | Pass |
| TC-23 to TC-25 | P-ST-01 to 03 | ST_01 to ST_03 | Pass | Pass |
| TC-26 | P-ST-04 | ST_04 | Pass | **Fail** |
| TC-27 to TC-29 | P-ST-05 to 07 | ST_05 to ST_07 | Pass | Pass |
| TC-30 to TC-33 | P-FI-01 to 04 | FI_01 to FI_04 | Pass | Pass |
| TC-34 | P-FI-05 | FI_05 | Pass | **Fail** |
| TC-35, TC-36 | P-AI-01, 02 | AI_01, AI_02 | Pass | Pass |
| TC-37 | P-AI-03 | AI_03 | Pass | **Fail** |
| TC-38, TC-39 | P-AI-04, 05 | AI_04, AI_05 | Pass | Pass |

Extra A3 tests with no plan ID: UT_12, IT_02, IT_05, IT_11, FI_06, FI_07, FI_08. All pass on both.

## Regression totals (Q2b)
| Run | Passed | Failed |
|---|---|---|
| A3 suite on V1 | 88 | 0 |
| A3 suite, unchanged, on V2 | 79 | 9 |
| Full suite on V2 after updating expected values, adding A4 tests and fixing DEF-03 | 103 | 0 |

| A3 test and input | Old expectation | V2 result | Action |
|---|---|---|---|
| UT_09 and AI_03, 0.199999 | LOW | MEDIUM | Boundary moved to 0.149999 |
| UT_10 and AI_03, 0.349999 | MEDIUM | HIGH | Boundary moved to 0.249999 |
| AI_03, sample patient (0.3512) | Low confidence, rule fallback | AI result used | Expected cutoffs updated |
| IT_06, 0.10 | Confidence HIGH | Confidence MEDIUM (0.05 from 0.15) | Input changed to 0.05 |
| IT_06, 0.25 | MEDIUM risk | Low confidence, rule fallback (equals the new cutoff) | Input changed to 0.20 |
| ST_04, 0.25 | MEDIUM shown | HIGH shown (rule fallback) | Input changed to 0.20 |
| FI_05, 0.20 | Low-confidence fallback | AI result used | Input changed to 0.15 |

## New tests (Q2c)
| ID | Type | Cases | First run | Retest |
|---|---|---|---|---|
| TC-40 | Boundary value | 4 | Pass | Pass |
| TC-41 | Invalid input | 1 | Pass | Pass |
| TC-42 | Malformed AI output | 4 | **3 failed** | Pass |
| TC-43 | AI timeout and fallback | 1 | Pass | Pass |
| TC-44 | Behavior V2 should change | 1 | Pass | Pass |
| TC-45 | Review margin at the new cutoff | 4 | Pass | Pass |

**DEF-03 (TC-42):** when the AI returned `None`, a list or text, `validate_output` raised
`AttributeError`. The booking still fell back to the rules, but the reason was recorded as
"AI unavailable" instead of "Invalid AI output". Fix: reject any output that is not a
dictionary (`core/validation.py`). This defect was already present in V1.

## AI tool record (Q2a)
- Tool: Claude (model Claude Opus 5.5), Claude app, 20 December 2026.
- The request was made in a chat, not as one prompt. The student's messages were "what to do in
  assis" (with the A4 PDF), then the A3 report and project ZIP, then "yes". The "yes" accepted
  Claude's proposal to lower the cutoffs from 0.20 / 0.35 to 0.15 / 0.25 and keep the same model.
  Copy that chat into the appendix as the exact prompt.
- Raw output: `raw_output_1_cutoffs.diff` and `raw_output_2_def03_fix.diff`. Claude also wrote
  the A4 tests, the changed A3 expectations, the test-set and comparison scripts, and this file.
- Accepted / edited / rejected, and why: **to be written by the group.**

Options compared on 3,474 tuning appointments with history, booked and visited 18-24 May (365 no-shows):

| Cutoffs | Review margin | Recall | Precision | Flagged HIGH | Fallback |
|---|---|---|---|---|---|
| 0.20 / 0.35 (V1) | 0.03 | 8.8% | 35.2% | 2.6% | 13.4% |
| 0.20 / 0.25 | 0.03 | 28.5% | 30.2% | 9.9% | 17.5% |
| **0.15 / 0.25 (V2)** | 0.03 | 28.8% | 30.2% | 10.0% | 17.7% |
| 0.15 / 0.25 | 0.01 | 34.2% | 29.1% | 12.4% | 6.1% |
