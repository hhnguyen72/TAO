# Model card: HGB (TAO v2)

A histogram gradient boosting classifier that predicts whether a recorded attack failed (class 0) or succeeded (class 1). Source: `src/train.py`, model name `hgb`.

## Intended use

- **For:** training and learning, such as discussing how incident features relate to outcomes and why accuracy misleads on imbalanced data.
- **Not for:** operational decisions, threat prediction, resource allocation, or judging any person, group or nationality.
- It runs locally in the Streamlit app.

## Data

- Global Terrorism Database (GTD), 181,691 incidents from 1970 to 2017. It is not included in this repository. START's terms allow non-commercial research and do not allow the raw data to be posted publicly. The README has START's citation.
- **Features (7):** Year, Month, Region, Attack_Type, Weapon_Type, ismilitary, Nationality.
- **Target:** `success`. About 11% of incidents failed. Success follows the GTD's own coding. Failed attacks were attempted but not recorded as successful.
- **Split:** seed 42, stratified 60/20/20 (109,014 train, 36,338 validation, 36,339 test). The test rows are the ones used by the original notebook.

## Data limits

- It ends in 2017, and reporting bias may lead to underreported incidents.
- The failure rate rises over time: about 7 to 9% through 2011, and 21% in 2017. Some of that may come from how incidents were recorded.
- The seven features carry little signal. Identical feature values appear with both outcomes.
- In an earlier check, 79% of test rows shared an exact feature combination with a row in the notebook's 80% training set, so random-split scores may be optimistic.

## Training

- Preprocessing: categories become integer codes, missing nationality becomes "Unknown", and unseen categories become missing. Encoders are fitted on training rows only.
- `HistGradientBoostingClassifier` with native categorical features and seed 42. Its other settings are the defaults. They were not tuned.
- **Threshold 0.343:** the model predicts failure when its failure score is at least 0.343. It was chosen on validation rows as the highest failed-attack recall with precision of at least 0.50.

## Results (test rows, run once)

Majority baseline (always "success"): accuracy 0.8896.

| Model | Accuracy | Failed attacks caught (of 4,012) | Failed recall | Failed precision | Failed F1 | PR-AUC (0) |
|---|---|---|---|---|---|---|
| Vanguard, tuned threshold | 0.8928 | 817 | 0.204 | 0.539 | 0.296 | 0.377 |
| **HGB, tuned threshold** | 0.8939 | **1,108** | **0.276** | 0.538 | 0.365 | 0.422 |

- Recall gain over Vanguard at the same precision: +0.073 (95% interval +0.060 to +0.086).
- **Two tests were run, and both are published.** The first rule, fixed before any experiment, found no meaningful improvement over Vanguard at its 0.5 threshold. The comparison above is a follow-up. Its question came from the validation results, and its rule was written before the run. See `reports/experiments.md`.
- Against the published Vanguard (0.5 threshold, 996 caught, precision 0.516), HGB catches 112 more: a recall gain of 0.028, under the 0.03 bar.
- The first rule also said to ship no new model if nothing qualified. HGB is in the app by a later choice, made after the follow-up test.
- The test rows are not fully fresh: the original models were measured on them.
- **Later years:** trained through 2013 and checked on 2015 to 2017, recall falls to 0.206 at 0.531 precision (PR-AUC 0.379).

## Known failure modes

- **It misses most failed attacks:** 2,904 of 4,012 on the test rows.
- **Many failure alarms are wrong:** about 46%.
- **Newer data:** recall drops on later years.
- **Scores are not calibrated.** The app's confidence is the model's own score, and can be below 50% for a predicted failure because of the threshold.
- **Year and Nationality** are inputs, so the model can learn how and where incidents were recorded instead of why attacks fail.
- **No subgroup check was done.** Performance by region or nationality is unknown.

## Ethical considerations

- The data describes real violence and real victims. Treat examples with care.
- Using nationality and region risks reinforcing stereotypes. Predictions describe recorded incidents, not groups of people.
- A predicted failure must not be read as safety, and a predicted success must not be read as a forecast.
- Keep a person in charge of any judgment made while using this tool.

## Reproduce

```bash
python src/train.py --model vanguard --lock
python src/experiments.py
python src/train.py --model hgb --tune
python src/evaluate.py --model hgb
```

`src/confirm.py` holds the follow-up rule and refuses to run while its saved result exists.
