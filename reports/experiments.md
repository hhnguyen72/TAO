# v2 experiments

Class 0 is a failed attack. The rule below was fixed before any experiment ran. Every run is listed.

## Result

**No model meaningfully improves on Vanguard.** The rule picked a tuned HistGradientBoosting model, but its gain in failed-attack recall is +0.0052 (95% interval -0.0072 to +0.0187). The rule needs at least +0.03 and an interval above zero.

## Rule

1. Drop any model with failed-attack precision under 0.50.
2. Highest failed-attack recall wins.
3. Within 0.01: higher PR-AUC, then the simpler model.
4. Meaningful: recall at least 0.03 above Vanguard at 0.5, with a bootstrap 95% interval above zero.
5. If nothing qualifies, report no meaningful improvement and ship no new model.

## Data

Seed 42, stratified: train 109,014, validation 36,338, test 36,339. The numbers below are on validation rows. The test rows were used only for E0 and once for the follow-up test, and they are not fully fresh: the README models were already measured on them.

## E0: baseline lock (README test rows, trained on 80%)

| Model | Accuracy | Failed attacks caught | Confusion | Matches README |
|---|---|---|---|---|
| Scout | 0.8929 | 263 of 4,012 | [[263, 3749], [142, 32185]] | Yes |
| Vanguard | 0.8912 | 996 of 4,012 | [[996, 3016], [936, 31391]] | Yes |

## E1 to E4 (validation rows; majority baseline accuracy 0.8896)

| Experiment | Accuracy | Failed recall | Failed precision | Failed F1 | PR-AUC (0) | Runtime | Notes |
|---|---|---|---|---|---|---|---|
| E1 scout, 0.5 | 0.8934 | 0.0783 | 0.6408 | 0.1395 | 0.3173 | 4.7 s | Reference logistic regression |
| E1 scout, tuned 0.378 | 0.8896 | 0.1513 | 0.5000 | 0.2323 | 0.3173 | 4.7 s | Threshold set for the precision floor |
| E1 vanguard, 0.5 | 0.8860 | 0.2602 | 0.4703 | 0.3350 | 0.3633 | 9.2 s | Reference for the 0.03 rule; below the floor on these rows |
| E1 vanguard, tuned 0.573 | 0.8897 | 0.2046 | 0.5009 | 0.2906 | 0.3633 | 9.2 s | Threshold set for the precision floor |
| E2 scout_balanced, 0.5 | 0.6702 | 0.7066 | 0.2078 | 0.3212 | 0.3051 | 4.0 s | Below the floor: about 4 in 5 alarms are wrong |
| E2 scout_balanced, tuned 0.844 | 0.8896 | 0.1164 | 0.5005 | 0.1889 | 0.3051 | 4.0 s | Threshold set for the precision floor |
| E3 vanguard_balanced, 0.5 | 0.8182 | 0.5209 | 0.3085 | 0.3875 | 0.3544 | 9.1 s | Below the floor |
| E3 vanguard_balanced, tuned 0.813 | 0.8897 | 0.2086 | 0.5015 | 0.2947 | 0.3544 | 9.1 s | Threshold set for the precision floor |
| E4 hgb, 0.5 | 0.8963 | 0.1451 | 0.6312 | 0.2359 | 0.3979 | 0.4 s | Highest accuracy |
| E4 hgb, tuned 0.343 | 0.8897 | 0.2655 | 0.5007 | 0.3470 | 0.3979 | 0.4 s | **Top by the rule**, but not a meaningful gain |

Runtime is the fit time. A tuned threshold was chosen on the same validation rows it is measured on, so its precision sits at about 0.50 by construction and may be lower on new rows.

## E5: time check (robustness only; cannot change the winner)

Trained through 2013 (100,177), threshold tuned on 2014 (13,538), checked on 2015-2017 (31,637). Seed-42 test rows are left out so the test set stays sealed. Majority baseline on the checked rows: 0.8199.

| Model | Accuracy | Failed recall | Failed precision | Failed F1 | PR-AUC (0) |
|---|---|---|---|---|---|
| vanguard, 0.5 | 0.8128 | 0.1582 | 0.4443 | 0.2333 | 0.3231 |
| vanguard, tuned on 2014 | 0.8225 | 0.1029 | 0.5371 | 0.1727 | 0.3231 |
| hgb, 0.5 | 0.8327 | 0.1413 | 0.6675 | 0.2332 | 0.3793 |
| hgb, tuned on 2014 | 0.8242 | 0.2062 | 0.5307 | 0.2971 | 0.3793 |

## Observations after the fact (not part of the rule)

- HistGradientBoosting has the best PR-AUC on validation (0.398 vs 0.363 for Vanguard) and in the time check (0.379 vs 0.323).
- At the same 0.50 precision, it catches 0.265 of failed attacks against 0.205 for a tuned Vanguard. The rule compares with Vanguard at 0.5, whose precision on these rows is only 0.470.
- Balanced class weights raise recall only by giving up precision. Their PR-AUC is lower than the unweighted versions.
- Recall at 0.5 is lower on 2015-2017 for both models, where failures are more common.

## Follow-up test: HistGradientBoosting vs Vanguard (test rows, run once)

The first rule compared models held to a precision floor with a Vanguard that had none. This second question was asked after seeing the validation results, so it is a follow-up, not part of the first rule. Its rule was written in `src/confirm.py` before the run: both models use their validation thresholds for 0.50 precision, and HGB passes only with at least +0.03 failed-attack recall and an interval above zero.

| Model | Accuracy | Failed attacks caught | Failed recall | Failed precision | Failed F1 | PR-AUC (0) | Confusion |
|---|---|---|---|---|---|---|---|
| Vanguard, tuned 0.573 | 0.8928 | 817 of 4,012 | 0.2036 | 0.5386 | 0.2955 | 0.3774 | [[817, 3195], [700, 31627]] |
| HGB, tuned 0.343 | 0.8939 | 1,108 of 4,012 | 0.2762 | 0.5379 | 0.3650 | 0.4222 | [[1108, 2904], [952, 31375]] |

Majority baseline 0.8896. Recall gain **+0.0725** (95% interval +0.0601 to +0.0857). **Passed.** Both models kept precision above 0.50.

How to read it:

- Against the published Vanguard (0.5 threshold, trained on 80% of rows: 996 caught, precision 0.516), HGB catches 112 more, a recall gain of 0.028. That is under the 0.03 bar, so the first rule's answer does not change.
- HGB still misses 2,904 of 4,012 failed attacks, and about 46% of its failure alarms are wrong.
- Rule 5 said to ship no new model after the first result. HGB was added to the app anyway, as a choice made after the follow-up test, to show the trade-off beside the original models.
- The test rows are random, not later in time, and the README models were already measured on them.

## Not done

- HistGradientBoosting hyperparameters were not tuned.

Reproduce: `python src/train.py --model vanguard --lock`, then `python src/experiments.py`.
