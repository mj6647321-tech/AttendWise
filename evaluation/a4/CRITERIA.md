# Assignment 4 evaluation plan (written before any V0/V1/V2 run on the new test set)

**Module:** AI no-show risk scoring (`ai/adapter.py`, `core/business_rules.py`, `core/service.py`).

**Scope:** patients with at least one earlier appointment. The app never sends a
patient with no history to the AI (`UNASSESSED`), so such cases cannot test the module.

**Pass rule:** HIGH means "predicted no-show"; LOW or MEDIUM means "predicted attended".
An output passes when this prediction matches the attendance recorded in the dataset.

**Minimum results for V2 (run 1)**

| Measure | Minimum |
|---|---|
| Quality: recall for the no-show class | at least 25% |
| Quality: precision for the no-show class | at least 25% |
| Consistency: same pass/fail in all three runs | 30 of 30 cases |
| Response time: median | under 300 ms |

**New test set:** 30 cases drawn with seed 2026 from appointments booked before and
visited on or after 25 May 2016. They were in neither V1's training data nor the A3
evaluation sets. The sampling rules are in `make_test_set.py` and never look at a model score.

| Category | Cases | Definition | No-shows |
|---|---|---|---|
| Common | 15 | 1-4 earlier visits, age under 80, no scholarship, under 2 earlier no-shows | 5 |
| Rare | 10 | At least one of: 5+ earlier visits, age 80+, 2+ earlier no-shows | 3 |
| Difficult | 5 | History points the wrong way (see below) | 2 |

Difficult: 3 patients who missed at least half of their earlier visits and booked
14+ days ahead but attended; 2 patients with no earlier no-show and under 7 days'
lead time who did not attend. These are chosen to mislead, so they lower every version's score.
