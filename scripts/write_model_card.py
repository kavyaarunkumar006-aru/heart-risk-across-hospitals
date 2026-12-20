"""Write MODEL_CARD.md from results/results.json, so the card's numbers always match the experiments.

Usage:  python scripts/write_model_card.py   (after scripts/run_experiments.py)
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results" / "results.json").read_text())
META = json.loads((ROOT / "models" / "model_meta.json").read_text())

LABELS = {"cleveland": "Cleveland (USA)", "hungary": "Budapest (Hungary)",
          "switzerland": "Zurich & Basel (Switzerland)", "va_long_beach": "Long Beach VA (USA)"}
SITES = list(LABELS)


def pct(x):
    return f"{x * 100:.0f}%"


best = R["best_model"]
loho = R["loho"][best]
tuned = R["threshold"]["loho_at_tuned"]
age = R["fairness"]["age_group"]

perf_rows = "\n".join(
    f"| {LABELS[s]} | {R['profile'][s]['n']} | {pct(R['profile'][s]['prevalence'])} | "
    f"{loho[s]['auc']:.2f} ({loho[s]['auc_ci'][0]:.2f} to {loho[s]['auc_ci'][1]:.2f}) | "
    f"{loho[s]['calibration_gap'] * 100:+.0f} points | {pct(tuned[s]['recall'])} | {pct(tuned[s]['specificity'])} |"
    for s in SITES
)
age_rows = "\n".join(
    f"| {g} | {r['n']} | {pct(r['recall'])} ({pct(r['recall_ci'][0])} to {pct(r['recall_ci'][1])}) | "
    f"{pct(r['specificity'])} ({pct(r['specificity_ci'][0])} to {pct(r['specificity_ci'][1])}) |"
    for g, r in age.items()
)
sex_lines = []
for s, d in R["fairness"]["sex_within_site"].items():
    for g, r in d.items():
        if r["assessable"]:
            sex_lines.append(f"- {LABELS[s]}, {g.lower()}: {pct(r['recall'])} of sick patients caught "
                             f"({pct(r['recall_ci'][0])} to {pct(r['recall_ci'][1])}; {r['n_disease']} sick)")
        else:
            sex_lines.append(f"- {LABELS[s]}, {g.lower()}: not assessable ({r['n_disease']} sick, "
                             f"{r['n_healthy']} healthy)")

card = f"""# Model card: heart risk across hospitals

## Model

- **Type:** {META['model_label']} (scikit-learn {META['sklearn_version']}), with median / most-frequent imputation inside the pipeline.
- **Inputs (10, recorded at all four hospitals):** {", ".join(META['features'])}. Fluoroscopy (`ca`), thallium scan (`thal`) and ST slope are deliberately left out because most hospitals did not record them.
- **Output:** estimated probability that coronary angiography shows more than 50% narrowing of a major vessel, plus a flag at the screening threshold of {pct(META['threshold'])} (chosen to catch about {pct(META['target_recall'])} of sick patients in cross-validation).
- **Trained on:** {sum(META['trained_on'].values())} patients from four hospitals (UCI Heart Disease data, Janosi et al. 1988).

## Intended use

Research and teaching: showing how a clinical prediction model behaves when moved between hospitals. **It is not a medical device and must not be used to diagnose, triage or reassure anyone.**

Out of scope: screening the general public (every patient in the data had already been referred for angiography), any population unlike 1980s angiography patients in the USA, Hungary and Switzerland, and any decision about a real patient.

## Performance at hospitals the model has not seen

Leave one hospital out: trained on the other three hospitals, tested on the one named. Risk-level error is the average predicted risk minus the actual disease rate. Sick caught and healthy cleared use the screening threshold.

| Test hospital | Patients | Disease rate | ROC-AUC (95% CI) | Risk-level error | Sick caught | Healthy cleared |
|---|---|---|---|---|---|---|
{perf_rows}

Switzerland has only {R['profile']['switzerland']['n'] - R['profile']['switzerland']['n_disease']} patients without disease, so its results are very uncertain.

## Fairness

By age (patients from unseen hospitals):

| Age | Patients | Sick caught | Healthy cleared |
|---|---|---|---|
{age_rows}

Most healthy patients aged 60 and over are flagged. By sex, assessed only with at least 10 sick and 10 healthy patients:

{chr(10).join(sex_lines)}

No consistent sex gap is shown, but the data cannot rule one out: Long Beach VA and Switzerland had almost no women.

## Known limitations

- Data from about 900 patients collected in the 1980s at four hospitals; all were referred for angiography, so referral bias is built in.
- Missing tests differ by hospital; the missing-value pattern alone identifies the hospital in {pct(R['missing']['fingerprint']['site_accuracy_from_missingness'])} of patients. Risk levels at a new hospital can be far off (see the Findings tab), even when ranking is good.
- Probabilities are not calibrated for any new hospital. A new site should recalibrate with at least 25 to 50 local patients before trusting the risk level.
- The UCI files hold fewer Hungarian and Swiss patients than the original 1989 study describes.

## Ethics and data

Public, de-identified data (CC BY 4.0). No new patient data were collected. Reporting follows the TRIPOD+AI checklist (docs/TRIPOD_AI.md).
"""
(ROOT / "MODEL_CARD.md").write_text(card)
print("Wrote MODEL_CARD.md")
