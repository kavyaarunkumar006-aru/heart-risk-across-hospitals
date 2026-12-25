# Heart risk across hospitals

**Does a heart disease model trained at one hospital still work at another?** A replication and extension of Detrano et al. (1989) on 920 patients from four hospitals in the USA, Hungary and Switzerland, focused on a question that most machine-learning projects on these data skip: what happens to the tests that a hospital did not do.

[![CI](https://github.com/kavyaarunkumar006-aru/heart-risk-across-hospitals/actions/workflows/ci.yml/badge.svg)](https://github.com/kavyaarunkumar006-aru/heart-risk-across-hospitals/actions/workflows/ci.yml)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://heart-risk-across-hospitals-ydjbawe5caktrokgryjagd.streamlit.app/)

**Live app:** https://heart-risk-across-hospitals-ydjbawe5caktrokgryjagd.streamlit.app/

> Research and education only. This is not a medical device and must not be used to diagnose anyone.

## Summary

- **How missing tests are handled barely changes how well models rank patients** (leave-one-hospital-out ROC-AUC 0.80 to 0.81 for all four methods), **but it decides whether their risk levels can be trusted.** Filling missing scans with "typical" values made a Cleveland-trained model underestimate disease by 30 points at Long Beach VA and 38 points in Switzerland.
- **Detrano's 1989 approach, one model per combination of available tests, gives the best-calibrated risks** at unseen hospitals (average error 10 points, against 17 for filling in) and reproduces the direction of the 1989 results.
- **The missing-value pattern is a hospital fingerprint:** it alone identifies the hospital for 85% of patients (guessing: 33%) and "predicts" disease with AUC 0.75 when hospitals are pooled, falling to 0.49 to 0.71 at an unseen hospital. Pooled random splits, the usual setup, are inflated by this shortcut.
- **A new hospital needs local data:** 10 local patients cut Switzerland's 24-point error to 4 points, but where the model was already close, 10 patients added noise; 25 to 50 are safer.
- **Fairness:** the clearest problem is age, where only 29% of healthy patients aged 60 and over are correctly cleared. Sex gaps point in opposite directions in Cleveland and Budapest and cannot be assessed at all in Long Beach or Switzerland, which had almost no women.

![Over- and underestimation by method](results/figures/02_missing_strategies.png)

## Background

In 1989, the clinicians who collected these data built a logistic regression on 303 Cleveland patients and applied it at Budapest, Long Beach and Zurich/Basel. It overestimated disease in Budapest (by 10 points) and Long Beach (5) and underestimated it in Switzerland (7) ([Detrano et al. 1989](https://doi.org/10.1016/0002-9149%2889%2990524-9)). Most machine-learning work since then has pooled the hospitals or used Cleveland alone, with random train/test splits that never test a new hospital. Methodologists recommend the opposite: validate by leaving one centre out at a time ([Steyerberg & Harrell 2016](https://doi.org/10.1016/j.jclinepi.2015.04.005)) and check calibration, not just discrimination ([Van Calster et al. 2019](https://doi.org/10.1186/s12916-019-1466-7)). Missing data deserve special care, because a model that learns from *which* values are missing works only as long as hospitals keep the same habits ([Groenwold 2020](https://doi.org/10.1186/s41512-020-00077-0)).

A short literature review is in [`docs/literature_review.md`](docs/literature_review.md).

## Research question

1. How should a model handle tests that a new hospital did not do?
2. Can a 1989 result be reproduced with modern methods, and does it still hold?
3. Why do hospitals differ, how much local data fixes the difference, and is the model fair across age and sex?

## Data

UCI Heart Disease ([Janosi et al. 1988](https://doi.org/10.24432/C52P4X), CC BY 4.0): patients referred for coronary angiography between 1981 and 1987, without prior infarction or valve disease. Outcome: more than 50% narrowing of a major vessel. Thirteen inputs: age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, maximum heart rate, exercise angina, ST depression, ST slope, vessels on fluoroscopy (`ca`) and thallium scan (`thal`).

| Hospital | Patients | Disease rate | Women | Cholesterol missing | `ca` missing | `thal` missing |
|---|---|---|---|---|---|---|
| Cleveland (USA) | 303 | 46% | 97 | 0% | 1% | 1% |
| Budapest (Hungary) | 294 | 36% | 81 | 8% | 99% | 90% |
| Zurich & Basel (Switzerland) | 123 | 93% | 10 | 100% | 96% | 42% |
| Long Beach VA (USA) | 200 | 74% | 6 | 28% | 99% | 83% |

**Data quality.** Cholesterol of 0 (123 Swiss and 49 Long Beach patients) and blood pressure of 0 are impossible and are treated as missing. The UCI files contain 2 exact duplicate rows (kept). They hold fewer Hungarian and Swiss patients than the 1989 paper describes (294 and 123 against 425 and 143). A widely used merged 1,190-patient version of these data contains 272 duplicates and missing values set to 0, which inflates the 98%-accuracy results often reported; this project uses the original UCI files.

## Methods

- **Four ways to handle missing tests**, all with logistic regression so that only the handling differs: fill in typical values; fill in plus "was missing" flags; only the 10 inputs every hospital records; and one model per combination of available tests (Detrano's approach, `PatternSubmodelClassifier` in `src/heartrisk/missing.py`).
- **Validation designs:** train at Cleveland and test unchanged elsewhere (as in 1989); leave one hospital out; 5-fold cross-validation within Cleveland for comparison.
- **Measures:** ROC-AUC with 95% bootstrap intervals; average predicted minus actual rate (calibration-in-the-large); calibration by fifths of predicted risk; Brier score; share correctly classified at thresholds 0.4, 0.5 and 0.6 (as in 1989 Table III); recall and specificity.
- **Hospital fingerprint:** logistic regression on the 13 "was missing" indicators alone, predicting the hospital and the disease.
- **Recalibration:** shift predicted risks so their average matches 10, 25 or 50 random local patients; 200 repeats per size.
- **Fairness:** recall and specificity by age group and sex on out-of-hospital predictions; sex assessed within a hospital only with at least 10 sick and 10 healthy patients.
- **Final model:** Random Forest on the 10 shared inputs, trained on all four hospitals, with a threshold chosen to catch 90% of sick patients in cross-validation, and SHAP explanations. No class-imbalance methods were used.

Every number in this README, the app and the model card comes from `results/results.json`, written by `scripts/run_experiments.py`.

## Results

### Missing tests

| Method | Mean AUC, leave one hospital out | Mean risk-level error | Error at Long Beach (trained at Cleveland) | Error in Switzerland (trained at Cleveland) |
|---|---|---|---|---|
| Fill in typical values | 0.80 | 17 points | -30 | -38 |
| Fill in + "was missing" flags | 0.81 | 13 points | -37 | -49 |
| Shared inputs only | 0.81 | 13 points | -3 | -24 |
| One model per test combination (Detrano) | 0.80 | 10 points | 0 | -25 |

Filling in a missing scan as "normal" makes every patient at a hospital that rarely scans look healthier. Leaving the scan out of the patient's model, as Detrano did, avoids that. All methods underestimate Switzerland, where 93% of patients had disease, and only 8 Swiss patients were disease-free, so those estimates are very uncertain.

### Replication of Detrano et al. (1989)

Trained at Cleveland, one model per test combination:

| Hospital | Over/underestimation, 1989 | Ours | Correct at 0.4 (1989 / ours) | at 0.5 | at 0.6 |
|---|---|---|---|---|---|
| Budapest | +10 | +7 | 74% / 80% | 77% / 83% | 82% / 85% |
| Long Beach VA | +5 | 0 | 78% / 76% | 79% / 76% | 79% / 72% |
| Zurich & Basel | -7 | -25 | 82% / 79% | 81% / 74% | 78% / 69% |

The 1989 pattern reproduces in Budapest and Long Beach. The Swiss difference is larger than in 1989, possibly because the UCI Swiss file holds a sicker subset (93% disease) than the 1989 Swiss group.

![Calibration by fifths](results/figures/03_detrano_quintiles.png)

### Why the hospitals differ

Three things change between hospitals: **who is referred** (disease rates from 36% to 93%), **which tests are done** (fluoroscopy almost only in Cleveland), and **what a test result means**: an exercise ST depression of 1 mm or more caught 66% of sick patients in Cleveland but 40% in Switzerland, and correctly cleared 85% of healthy patients in Budapest but 53% at Long Beach. Detrano et al. also report that only in Cleveland were test results hidden from the doctors deciding on angiography, so referral bias affects the other three hospitals.

![Test accuracy by hospital](results/figures/04_test_accuracy_by_hospital.png)

### Recalibration

| Local patients | 0 | 10 | 25 | 50 |
|---|---|---|---|---|
| Budapest | 6.4 | 6.9 | 4.9 | 3.4 |
| Zurich & Basel | 23.5 | 3.8 | 3.4 | 3.1 |
| Long Beach VA | 3.1 | 7.9 | 5.7 | 4.4 |

Median risk-level error in percentage points (shared-inputs model trained at Cleveland). Recalibration helps where a model is far off; with only 10 patients it adds noise where the model was already close.

![Recalibration](results/figures/05_recalibration.png)

### Fairness

| Age | Patients | Sick caught | Healthy cleared |
|---|---|---|---|
| Under 50 | 292 | 77% | 78% |
| 50 to 59 | 375 | 86% | 63% |
| 60 and over | 253 | 92% | 29% (19% to 40%) |

By sex, sick patients caught: Cleveland women 92% and men 86%; Budapest women 67% (only 12 sick women; interval 36% to 92%) and men 91%. Long Beach VA (6 women) and Switzerland (10 women) cannot be assessed. Exercise ECG is known to be less accurate in women ([Kwok et al. 1999](https://doi.org/10.1016/s0002-9149%2898%2900963-1)), so a sex gap is plausible but not shown by these data.

![Fairness](results/figures/06_fairness.png)

## Discussion

The usual question, "which algorithm is most accurate?", matters least here: three model families and four missing-data methods rank patients about equally well. What decides whether a model can be used at a new hospital is whether its risk levels transfer, and that depends on how missing tests are handled and on local recalibration. A 1989 design choice, using only the tests a patient actually had, still outperforms the common practice of filling gaps with typical values. Results from pooled random splits, the setup behind most high reported accuracies on these data, are flattered by a hospital fingerprint in the missing values.

## Limitations

- About 900 patients collected in the 1980s; every patient was already referred for angiography, so the results do not apply to screening the general public.
- Small groups: only 8 healthy Swiss patients and 16 women at Long Beach and Switzerland combined; intervals are wide.
- The UCI files are subsets of the 1989 cohorts, so the replication is approximate.
- No time-to-event or treatment information; subjective inputs (chest pain type, ECG reading) were rated by unknown assessors.
- The decision threshold was chosen for 90% recall; other uses would need another threshold.

## Next steps

Weighted recalibration for prevalence shift, multiple imputation trained per hospital, and validation on a contemporary cohort.

## The app

Try it online: [open the live app](https://heart-risk-across-hospitals-ydjbawe5caktrokgryjagd.streamlit.app/)

![App](docs/screenshots/findings.png)

Five tabs: **Findings** (all results above, interactive), **Risk explorer** (estimate and SHAP explanation for one patient, or a random real patient from any hospital), **Fairness audit**, **Model card** and **Data and method**.

## Run it

**Requirements:** Python 3.11 or newer.

```bash
git clone https://github.com/kavyaarunkumar006-aru/heart-risk-across-hospitals.git
cd heart-risk-across-hospitals
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux
pip install -e ".[analysis,app,api,dev]"

python scripts/run_experiments.py      # about 5 minutes; rewrites results/ and models/
python scripts/write_model_card.py     # regenerates MODEL_CARD.md from the results
streamlit run app/streamlit_app.py     # the app, at http://localhost:8501
uvicorn api.main:app --reload          # the API, docs at http://127.0.0.1:8000/docs
pytest                                  # tests
```

**API in Docker:**

```bash
docker build -t heart-risk-api .
docker run -p 8000:8000 heart-risk-api
```

**Put the app online (free):** push to GitHub, sign in at https://share.streamlit.io with GitHub, click **Create app**, choose this repository, branch `main` and file `app/streamlit_app.py`, then **Deploy**. Streamlit Cloud installs from `requirements.txt`.

## Project structure

```text
heart-risk-across-hospitals/
├── src/heartrisk/
│   ├── data.py          # loading and cleaning the four hospitals
│   ├── models.py        # model families
│   ├── missing.py       # four missing-data strategies, incl. Detrano's pattern submodels
│   ├── evaluate.py      # metrics, bootstrap intervals, recalibration
│   └── predict.py       # shared by the app and the API
├── scripts/
│   ├── run_experiments.py
│   └── write_model_card.py
├── app/streamlit_app.py
├── api/main.py          # FastAPI service
├── tests/               # pytest: data, models, missing-data strategies, API
├── data/raw/            # the four UCI files
├── results/             # results.json and figures
├── models/              # final model and its metadata
├── docs/                # literature review, TRIPOD+AI checklist, screenshots
├── MODEL_CARD.md
├── Dockerfile
└── .github/workflows/ci.yml   # lint, tests on Python 3.11 and 3.12, Docker build
```

## Reporting

The study is reported following TRIPOD+AI ([Collins et al. 2024](https://doi.org/10.1136/bmj-2023-078378)); the item-by-item mapping is in [`docs/TRIPOD_AI.md`](docs/TRIPOD_AI.md). The model card is [`MODEL_CARD.md`](MODEL_CARD.md).

## Credits

By [Kavya Arunkumar](https://github.com/kavyaarunkumar006-aru). This project grew out of an earlier single-hospital team project built with Kusuma ([kusumalingaraju](https://github.com/kusumalingaraju)) and Moksha ([heart-disease-prediction](https://github.com/kavyaarunkumar006-aru/heart-disease-prediction)).

Data: Andras Janosi (Hungarian Institute of Cardiology, Budapest), William Steinbrunn (University Hospital, Zurich), Matthias Pfisterer (University Hospital, Basel) and Robert Detrano (V.A. Medical Center, Long Beach, and Cleveland Clinic Foundation), via the UCI Machine Learning Repository.

No funding, no conflicts of interest, no protocol or registration, and no patient or public involvement.

## License

MIT for the code. The data are CC BY 4.0 from the UCI Machine Learning Repository.
