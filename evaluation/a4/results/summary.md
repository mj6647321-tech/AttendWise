# Assignment 4 measured results

| Measure | V0 Traditional | V1 AI (A3) | V2 AI (A4) |
|---|---|---|---|
| Pass rate, all cases (each run) | 18/30 (60.0%) | 17/30 (56.7%); 17/30 (56.7%); 17/30 (56.7%) | 14/30 (46.7%); 14/30 (46.7%); 14/30 (46.7%) |
| Pass rate: common | 10/15 (66.7%) | 9/15 (60.0%) | 9/15 (60.0%) |
| Pass rate: rare | 8/10 (80.0%) | 8/10 (80.0%) | 5/10 (50.0%) |
| Pass rate: difficult | 0/5 (0.0%) | 0/5 (0.0%) | 0/5 (0.0%) |
| Precision: No-show | 2/6 (33.3%) | 2/7 (28.6%) | 5/16 (31.2%) |
| Recall: No-show | 2/10 (20.0%) | 2/10 (20.0%) | 5/10 (50.0%) |
| Precision: Attended | 16/24 (66.7%) | 15/23 (65.2%) | 9/14 (64.3%) |
| Recall: Attended | 16/20 (80.0%) | 15/20 (75.0%) | 9/20 (45.0%) |
| Same pass/fail in all runs | Fixed rules | 30/30 (100.0%) | 30/30 (100.0%) |
| Fallback used | Not applicable | 12/30 (40.0%) | 10/30 (33.3%) |
| Median response time | 0.004 ms | 6.437 ms | 5.403 ms |
| Slowest response time | 0.008 ms | 9.693 ms | 8.346 ms |
| Computing time per 1,000 requests | 0.00 s | 6.56 s | 5.06 s |

## V2 against V0

|  | V0 passed | V0 failed |
|---|---|---|
| V2 passed | 10 | 4 |
| V2 failed | 8 | 8 |

## V2 against V1

|  | V1 passed | V1 failed |
|---|---|---|
| V2 passed | 10 | 4 |
| V2 failed | 7 | 9 |

## Every case (run 1)

`(rule)` means the app used its rule fallback instead of the AI score.

| Case | Type | Age / lead / prior / missed | Actual | Rule score | AI probability | V0 | V1 | V2 |
|---|---|---|---|---|---|---|---|---|
| N-01 | common | 45 / 6 / 1 / 0 | Attended | 0 | 0.285 | LOW PASS | MEDIUM PASS | HIGH FAIL |
| N-02 | common | 25 / 12 / 1 / 0 | Attended | 2 | 0.266 | MEDIUM PASS | MEDIUM PASS | MEDIUM PASS (rule) |
| N-03 | common | 66 / 10 / 3 / 0 | Attended | 1 | 0.178 | LOW PASS | LOW PASS (rule) | LOW PASS (rule) |
| N-04 | common | 62 / 20 / 1 / 0 | Attended | 2 | 0.182 | MEDIUM PASS | MEDIUM PASS (rule) | MEDIUM PASS |
| N-05 | common | 54 / 14 / 1 / 0 | Attended | 2 | 0.315 | MEDIUM PASS | MEDIUM PASS | HIGH FAIL |
| N-06 | common | 53 / 7 / 3 / 0 | Attended | 1 | 0.156 | LOW PASS | LOW PASS | LOW PASS (rule) |
| N-07 | common | 30 / 12 / 2 / 1 | Attended | 4 | 0.375 | HIGH FAIL | HIGH FAIL (rule) | HIGH FAIL |
| N-08 | common | 33 / 26 / 1 / 0 | Attended | 3 | 0.434 | MEDIUM PASS | HIGH FAIL | HIGH FAIL |
| N-09 | common | 10 / 35 / 1 / 0 | Attended | 2 | 0.377 | MEDIUM PASS | MEDIUM PASS (rule) | HIGH FAIL |
| N-10 | common | 47 / 6 / 1 / 0 | Attended | 0 | 0.262 | LOW PASS | MEDIUM PASS | LOW PASS (rule) |
| N-11 | common | 30 / 13 / 1 / 0 | No-show | 2 | 0.292 | MEDIUM FAIL | MEDIUM FAIL | HIGH PASS |
| N-12 | common | 6 / 7 / 2 / 0 | No-show | 1 | 0.277 | LOW FAIL | MEDIUM FAIL | LOW FAIL (rule) |
| N-13 | common | 10 / 22 / 1 / 0 | No-show | 2 | 0.373 | MEDIUM FAIL | MEDIUM FAIL (rule) | HIGH PASS |
| N-14 | common | 29 / 20 / 1 / 0 | No-show | 3 | 0.335 | MEDIUM FAIL | MEDIUM FAIL (rule) | HIGH PASS |
| N-15 | common | 39 / 22 / 1 / 1 | No-show | 4 | 0.382 | HIGH PASS | HIGH PASS | HIGH PASS |
| N-16 | rare | 66 / 5 / 7 / 0 | Attended | 0 | 0.123 | LOW PASS | LOW PASS | LOW PASS (rule) |
| N-17 | rare | 64 / 11 / 3 / 2 | Attended | 3 | 0.358 | MEDIUM PASS | MEDIUM PASS (rule) | HIGH FAIL |
| N-18 | rare | 80 / 6 / 1 / 0 | Attended | 0 | 0.227 | LOW PASS | LOW PASS (rule) | LOW PASS (rule) |
| N-19 | rare | 66 / 8 / 2 / 2 | Attended | 3 | 0.311 | MEDIUM PASS | MEDIUM PASS | HIGH FAIL |
| N-20 | rare | 57 / 28 / 12 / 0 | Attended | 2 | 0.180 | MEDIUM PASS | MEDIUM PASS (rule) | MEDIUM PASS |
| N-21 | rare | 52 / 1 / 2 / 2 | Attended | 3 | 0.307 | MEDIUM PASS | MEDIUM PASS | HIGH FAIL |
| N-22 | rare | 45 / 5 / 5 / 1 | Attended | 2 | 0.130 | MEDIUM PASS | LOW PASS | MEDIUM PASS (rule) |
| N-23 | rare | 22 / 5 / 5 / 1 | No-show | 3 | 0.192 | MEDIUM FAIL | MEDIUM FAIL (rule) | MEDIUM FAIL |
| N-24 | rare | 32 / 8 / 5 / 1 | No-show | 4 | 0.211 | HIGH PASS | HIGH PASS (rule) | MEDIUM FAIL |
| N-25 | rare | 45 / 13 / 2 / 2 | No-show | 3 | 0.311 | MEDIUM FAIL | MEDIUM FAIL | HIGH PASS |
| N-26 | difficult | 35 / 23 / 1 / 1 | Attended | 5 | 0.421 | HIGH FAIL | HIGH FAIL | HIGH FAIL |
| N-27 | difficult | 32 / 20 / 1 / 1 | Attended | 5 | 0.327 | HIGH FAIL | HIGH FAIL (rule) | HIGH FAIL |
| N-28 | difficult | 0 / 19 / 2 / 1 | Attended | 4 | 0.395 | HIGH FAIL | HIGH FAIL | HIGH FAIL |
| N-29 | difficult | 59 / 6 / 1 / 0 | No-show | 0 | 0.248 | LOW FAIL | MEDIUM FAIL | LOW FAIL (rule) |
| N-30 | difficult | 0 / 6 / 1 / 0 | No-show | 0 | 0.247 | LOW FAIL | MEDIUM FAIL | LOW FAIL (rule) |
