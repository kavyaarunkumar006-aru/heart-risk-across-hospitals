# Model card: heart risk across hospitals

## Model

- **Type:** Random Forest (scikit-learn 1.9.1), with median / most-frequent imputation inside the pipeline.
- **Inputs (10, recorded at all four hospitals):** age, trestbps, chol, thalach, oldpeak, sex, fbs, exang, cp, restecg. Fluoroscopy (`ca`), thallium scan (`thal`) and ST slope are deliberately left out because most hospitals did not record them.
- **Output:** estimated probability that coronary angiography shows more than 50% narrowing of a major vessel, plus a flag at the screening threshold of 43% (chosen to catch about 90% of sick patients in cross-validation).
- **Trained on:** 920 patients from four hospitals (UCI Heart Disease data, Janosi et al. 1988).

## Intended use

Research and teaching: showing how a clinical prediction model behaves when moved between hospitals. **It is not a medical device and must not be used to diagnose, triage or reassure anyone.**

Out of scope: screening the general public (every patient in the data had already been referred for angiography), any population unlike 1980s angiography patients in the USA, Hungary and Switzerland, and any decision about a real patient.

## Performance at hospitals the model has not seen

Leave one hospital out: trained on the other three hospitals, tested on the one named. Risk-level error is the average predicted risk minus the actual disease rate. Sick caught and healthy cleared use the screening threshold.

| Test hospital | Patients | Disease rate | ROC-AUC (95% CI) | Risk-level error | Sick caught | Healthy cleared |
|---|---|---|---|---|---|---|
| Cleveland (USA) | 303 | 46% | 0.87 (0.83 to 0.91) | +4 points | 87% | 65% |
| Budapest (Hungary) | 294 | 36% | 0.86 (0.81 to 0.90) | +12 points | 89% | 69% |
| Zurich & Basel (Switzerland) | 123 | 93% | 0.76 (0.56 to 0.96) | -32 points | 83% | 62% |
| Long Beach VA (USA) | 200 | 74% | 0.72 (0.63 to 0.80) | -9 points | 87% | 43% |

Switzerland has only 8 patients without disease, so its results are very uncertain.

## Fairness

By age (patients from unseen hospitals):

| Age | Patients | Sick caught | Healthy cleared |
|---|---|---|---|
| Under 50 | 292 | 77% (69% to 85%) | 78% (72% to 84%) |
| 50 to 59 | 375 | 86% (82% to 91%) | 63% (55% to 70%) |
| 60 and over | 253 | 92% (88% to 96%) | 29% (19% to 40%) |

Most healthy patients aged 60 and over are flagged. By sex, assessed only with at least 10 sick and 10 healthy patients:

- Cleveland (USA), men: 86% of sick patients caught (79% to 92%; 114 sick)
- Cleveland (USA), women: 92% of sick patients caught (80% to 100%; 25 sick)
- Budapest (Hungary), men: 91% of sick patients caught (85% to 97%; 94 sick)
- Budapest (Hungary), women: 67% of sick patients caught (36% to 92%; 12 sick)
- Zurich & Basel (Switzerland), men: not assessable (105 sick, 8 healthy)
- Zurich & Basel (Switzerland), women: not assessable (10 sick, 0 healthy)
- Long Beach VA (USA), men: 88% of sick patients caught (82% to 93%; 146 sick)
- Long Beach VA (USA), women: not assessable (3 sick, 3 healthy)

No consistent sex gap is shown, but the data cannot rule one out: Long Beach VA and Switzerland had almost no women.

## Known limitations

- Data from about 900 patients collected in the 1980s at four hospitals; all were referred for angiography, so referral bias is built in.
- Missing tests differ by hospital; the missing-value pattern alone identifies the hospital in 85% of patients. Risk levels at a new hospital can be far off (see the Findings tab), even when ranking is good.
- Probabilities are not calibrated for any new hospital. A new site should recalibrate with at least 25 to 50 local patients before trusting the risk level.
- The UCI files hold fewer Hungarian and Swiss patients than the original 1989 study describes.

## Ethics and data

Public, de-identified data (CC BY 4.0). No new patient data were collected. Reporting follows the TRIPOD+AI checklist (docs/TRIPOD_AI.md).
