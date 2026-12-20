"""Heart risk across hospitals: Streamlit app.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heartrisk.data import FEATURES, SITE_LABELS, SITES, load_all  # noqa: E402
from heartrisk.predict import DISCLAIMER, RiskModel  # noqa: E402

st.set_page_config(page_title="Heart risk across hospitals", page_icon="🫀", layout="wide")

SITE_COLORS = {"cleveland": "#2b6f8f", "hungary": "#c98a1b", "switzerland": "#b8324a", "va_long_beach": "#6b4c9a"}
MODEL_COLORS = {"logistic_regression": "#2b6f8f", "random_forest": "#6b4c9a", "gradient_boosting": "#2b8a6e"}
BAND_COLORS = {"lower": "#2b8a6e", "moderate": "#c98a1b", "higher": "#b8324a"}
NO_BAR = {"displayModeBar": False}

LABELS = {
    "age": "Age", "sex": "Sex", "cp": "Chest pain type", "trestbps": "Resting blood pressure",
    "chol": "Cholesterol", "fbs": "Fasting blood sugar above 120 mg/dL", "restecg": "Resting ECG",
    "thalach": "Maximum heart rate reached", "exang": "Chest pain during exercise",
    "oldpeak": "ST depression during exercise", "slope": "ST segment slope",
    "ca": "Vessels seen on fluoroscopy", "thal": "Thallium scan",
}
OPTIONS = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "No chest pain"},
    "fbs": {0: "No", 1: "Yes"},
    "restecg": {0: "Normal", 1: "ST-T abnormality", 2: "LV hypertrophy"},
    "exang": {0: "No", 1: "Yes"},
}
HELP = {
    "cp": "In these hospitals, patients with no chest pain had the highest disease rate: "
          "'silent' disease was common among people referred for testing.",
    "trestbps": "Blood pressure at rest, mm Hg. Leave empty if unknown.",
    "chol": "Serum cholesterol, mg/dL. Leave empty if unknown: the Swiss hospital rarely recorded it.",
    "thalach": "Highest heart rate during an exercise test, beats per minute.",
    "oldpeak": "How far the ST segment of the ECG dropped during exercise (mm).",
    "restecg": "Electrocardiogram at rest.",
    "fbs": "Blood sugar after fasting above 120 mg/dL.",
    "exang": "Whether exercise brought on chest pain (angina).",
}


@st.cache_resource
def load():
    results = json.loads((ROOT / "results" / "results.json").read_text())
    model = RiskModel(ROOT / "models")
    data = load_all(ROOT / "data" / "raw")
    return results, model, data


try:
    R, MODEL, DATA = load()
except FileNotFoundError as err:
    st.error(f"Results or model files are missing. Run `python scripts/run_experiments.py` first.\n\n{err}")
    st.stop()

SITE_ORDER = list(SITES)
BEST = R["best_model"]
MODEL_LABELS = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest",
                "gradient_boosting": "Gradient Boosting"}


def pct(x, digits=0):
    return f"{x * 100:.{digits}f}%"


def ci(pair, digits=2):
    return f"{pair[0]:.{digits}f} to {pair[1]:.{digits}f}"


# ---------------------------------------------------------------------------- header
N_PATIENTS = sum(v["n"] for v in R["profile"].values())
st.title("Heart risk across hospitals")
st.markdown(
    "**Does a heart disease model trained at one hospital still work at another?** A replication and extension of "
    f"Detrano et al. (1989) on {N_PATIENTS} patients from four hospitals in the USA, Hungary and Switzerland, "
    "with a focus on what happens to tests that a hospital did not do."
)
st.caption(DISCLAIMER)

tab_find, tab_explore, tab_fair, tab_card, tab_about = st.tabs(
    ["Findings", "Risk explorer", "Fairness audit", "Model card", "Data and method"])

STRATS = R["missing"]["labels"]
STRAT_COLORS = {"fill_in": "#b8324a", "fill_in_flags": "#c98a1b", "shared_inputs": "#2b6f8f",
                "pattern_submodels": "#2b8a6e"}
EXT = SITE_ORDER[1:]
SHORT = {s: SITE_LABELS[s].split(" (")[0] for s in SITE_ORDER}

# ---------------------------------------------------------------------------- findings
with tab_find:
    MC, ML = R["missing"]["cleveland_to"], R["missing"]["loho"]
    fp = R["missing"]["fingerprint"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hospitals / patients", f"4 / {N_PATIENTS}")
    c2.metric("Ranking (AUC), all four methods", f"{min(ML[k]['mean_auc'] for k in STRATS):.2f} to "
              f"{max(ML[k]['mean_auc'] for k in STRATS):.2f}", help="Mean over the four hospitals, leave one out")
    c3.metric("Risk-level error, filling in", f"{ML['fill_in']['mean_abs_gap'] * 100:.0f} points",
              help="Mean absolute gap between average predicted risk and actual disease rate, leave one hospital out")
    c4.metric("Risk-level error, Detrano's method", f"{ML['pattern_submodels']['mean_abs_gap'] * 100:.0f} points",
              delta=f"{(ML['pattern_submodels']['mean_abs_gap'] - ML['fill_in']['mean_abs_gap']) * 100:+.0f}",
              delta_color="inverse")

    st.markdown("##### 1. How a model handles missing tests decides whether its risks can be trusted elsewhere")
    st.write(
        "Fluoroscopy, the thallium scan and the ST slope were rarely done outside Cleveland. Four ways of handling "
        "that, all with the same logistic regression, rank patients almost equally well, but give very different "
        "risk levels at a new hospital. Filling in 'typical' (normal) values makes every patient look healthier."
    )
    fig = go.Figure()
    for k, label in STRATS.items():
        fig.add_bar(x=[SITE_LABELS[s] for s in EXT], y=[MC[k][s]["calibration_gap"] * 100 for s in EXT], name=label,
                    marker_color=STRAT_COLORS[k], hovertemplate="%{x}<br>%{y:+.0f} points<extra>" + label + "</extra>")
    det = R["detrano"]["published"]
    fig.add_scatter(x=[SITE_LABELS[s] for s in EXT], y=[det[s]["overestimation"] * 100 for s in EXT],
                    mode="markers", name="Detrano 1989", marker=dict(symbol="diamond", size=12, color="#1f2933"))
    fig.add_hline(y=0, line_color="#1f2933", line_width=1)
    fig.update_layout(barmode="group", height=380, yaxis_title="Average predicted minus actual rate (points)",
                      legend=dict(orientation="h", y=-0.18), margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True, config=NO_BAR)
    st.caption("Trained only at Cleveland. Below zero: the model underestimates disease at that hospital.")
    rows = [{"Method": STRATS[k], "Mean ROC-AUC": f"{ML[k]['mean_auc']:.3f}",
             "Mean risk-level error": f"{ML[k]['mean_abs_gap'] * 100:.1f} points",
             **{f"AUC {SHORT[s]}": f"{ML[k][s]['auc']:.2f}" for s in SITE_ORDER}} for k in STRATS]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Leave one hospital out: train on three hospitals, test on the fourth, for every hospital.")

    st.markdown("##### 2. The missing-value pattern is a hospital fingerprint")
    c1, c2, c3 = st.columns(3)
    c1.metric("Hospital identified from missing values alone", pct(fp["site_accuracy_from_missingness"]),
              help=f"Guessing the largest hospital: {pct(fp['site_accuracy_majority_baseline'])}")
    c2.metric("Disease AUC from missing values, hospitals pooled",
              f"{fp['disease_auc_from_missingness_pooled_cv']:.2f}")
    loho_vals = list(fp["disease_auc_from_missingness_loho"].values())
    c3.metric("…at a hospital not seen in training", f"{min(loho_vals):.2f} to {max(loho_vals):.2f}")
    st.write(
        "Which tests are missing says which hospital a patient came from, and the hospitals have very different "
        "disease rates. A model can therefore 'predict' disease from missingness when hospitals are mixed, but the "
        "shortcut fails at a new hospital. Results from pooled random splits, the usual setup, are inflated by it."
    )

    st.markdown("##### 3. Replicating Detrano et al. (1989)")
    rows = []
    for s in EXT:
        d, pr = det[s], MC["pattern_submodels"][s]
        rows.append({
            "Hospital": SITE_LABELS[s], "Patients (1989 / UCI)": f"{d['n']} / {R['profile'][s]['n']}",
            "Over/underestimation 1989": f"{d['overestimation'] * 100:+.0f}",
            "Ours: Detrano's method": f"{pr['calibration_gap'] * 100:+.0f}",
            "Ours: filling in": f"{MC['fill_in'][s]['calibration_gap'] * 100:+.0f}",
            **{f"Correct at {t} (1989 / ours)": f"{d['correct'][t] * 100:.0f}% / {pr['correct_at'][t] * 100:.0f}%"
               for t in ["0.4", "0.5", "0.6"]},
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Over/underestimation in percentage points. 'Correct' is the share of patients correctly classified "
               "at that probability threshold (1989: Table III). The UCI files hold fewer Hungarian and Swiss patients "
               "than the 1989 paper, so the comparison is approximate.")
    st.image(str(ROOT / "results" / "figures" / "03_detrano_quintiles.png"), use_container_width=True)

    st.markdown("##### 4. Why the hospitals differ")
    rows = []
    for s in SITE_ORDER:
        p = R["profile"][s]
        st_dep = R["why"]["st_depression_1mm"][s] or {}
        rows.append({"Hospital": p["label"], "Patients": p["n"], "Disease rate": pct(p["prevalence"]),
                     "Men": pct(1 - p["female_share"]), "Average age": f"{p['age_mean']:.0f}",
                     "No chest pain": pct(p["asymptomatic"]),
                     "ST test: sensitivity": pct(st_dep.get("sensitivity", float("nan"))),
                     "ST test: specificity": pct(st_dep.get("specificity", float("nan")))})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.write(
        "Three things change between hospitals: **who is referred** (disease rates from 36% to 93%), **which tests are "
        "done**, and **what a test result means** (the same exercise ST test caught 66% of sick patients in Cleveland "
        "but 40% in Switzerland). Detrano et al. also note that only at Cleveland were the test results hidden from "
        "the doctors deciding on angiography, so referral bias affects the other three hospitals."
    )

    st.markdown("##### 5. How many local patients does a new hospital need?")
    rc = R["recalibration"]
    fig = go.Figure()
    for s in EXT:
        r = rc["sites"][s]
        fig.add_scatter(x=rc["sizes"], y=[r[str(n)]["abs_gap_median"] * 100 for n in rc["sizes"]], mode="lines+markers",
                        name=SITE_LABELS[s], marker_color=SITE_COLORS[s],
                        hovertemplate="%{x} local patients: %{y:.1f} points<extra></extra>")
    fig.update_layout(height=320, xaxis=dict(title="Local patients used to recalibrate", tickvals=rc["sizes"]),
                      yaxis_title="Risk-level error (points, median)", legend=dict(orientation="h", y=-0.3),
                      margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True, config=NO_BAR)
    st.caption("The model's risks are shifted so their average matches the disease rate in a small local sample; "
               "200 random samples per size. Where the model is already close, 10 patients add more noise than they "
               "fix; where it is far off, 10 patients remove most of the error.")

# ---------------------------------------------------------------------------- risk explorer
with tab_explore:
    meta = MODEL.meta
    st.write(f"The final model is a **{meta['model_label']}** trained on all four hospitals, using the 10 inputs every "
             f"hospital records. It flags patients at or above **{pct(meta['threshold'])}**, the threshold chosen to "
             f"catch about {pct(meta['target_recall'])} of sick patients.")

    defaults = {"age": 54, "sex": 1, "cp": 4, "trestbps": 130, "chol": 230, "fbs": 0, "restecg": 0,
                "thalach": 140, "exang": 0, "oldpeak": 1.0}
    for k, v in defaults.items():
        st.session_state.setdefault(f"in_{k}", v)

    def load_patient(row):
        for k in defaults:
            v = row[k]
            st.session_state[f"in_{k}"] = None if pd.isna(v) else (float(v) if k == "oldpeak" else int(v))

    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.caption("Load a real patient from the data:")
        cols = st.columns(4)
        for col, s in zip(cols, SITE_ORDER):
            sample = DATA[DATA.site == s].sample(1, random_state=None).iloc[0]
            col.button(SITE_LABELS[s].split(" (")[0], on_click=load_patient, args=(sample,), use_container_width=True,
                       key=f"load_{s}", help=f"A random patient from {SITE_LABELS[s]}")

        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            c1.number_input("Age (years)", 18, 100, key="in_age")
            c2.radio("Sex", [0, 1], format_func=OPTIONS["sex"].get, key="in_sex", horizontal=True)
            c3.radio(LABELS["exang"], [0, 1], format_func=OPTIONS["exang"].get, key="in_exang", horizontal=True,
                     help=HELP["exang"])
            st.selectbox(LABELS["cp"], [1, 2, 3, 4], format_func=OPTIONS["cp"].get, key="in_cp", help=HELP["cp"])
            c1, c2 = st.columns(2)
            c1.number_input("Resting blood pressure (mm Hg)", 60, 250, key="in_trestbps", help=HELP["trestbps"])
            c2.number_input("Cholesterol (mg/dL)", 80, 700, key="in_chol", help=HELP["chol"])
            c1, c2 = st.columns(2)
            c1.number_input("Maximum heart rate (bpm)", 50, 230, key="in_thalach", help=HELP["thalach"])
            c2.number_input("ST depression (mm)", -3.0, 8.0, step=0.1, format="%.1f", key="in_oldpeak",
                            help=HELP["oldpeak"])
            c1, c2 = st.columns(2)
            c1.selectbox(LABELS["restecg"], [0, 1, 2], format_func=OPTIONS["restecg"].get, key="in_restecg",
                         help=HELP["restecg"])
            c2.radio(LABELS["fbs"], [0, 1], format_func=OPTIONS["fbs"].get, key="in_fbs", horizontal=True,
                     help=HELP["fbs"])

    patient = {k: st.session_state[f"in_{k}"] for k in defaults if st.session_state[f"in_{k}"] is not None}
    est = MODEL.predict(patient)

    with right:
        with st.container(border=True):
            g = go.Figure(go.Indicator(
                mode="gauge+number", value=est.probability * 100,
                number={"suffix": "%", "valueformat": ".0f", "font": {"size": 42}},
                gauge={"axis": {"range": [0, 100], "ticksuffix": "%"}, "bar": {"color": BAND_COLORS[est.band]},
                       "threshold": {"line": {"color": "#1f2933", "width": 3}, "thickness": 0.85,
                                     "value": est.threshold * 100},
                       "steps": [{"range": [0, 30], "color": "rgba(43,138,110,.14)"},
                                 {"range": [30, 60], "color": "rgba(201,138,27,.14)"},
                                 {"range": [60, 100], "color": "rgba(184,50,74,.14)"}]}))
            g.update_layout(height=230, margin=dict(l=36, r=36, t=24, b=0))
            st.plotly_chart(g, use_container_width=True, config=NO_BAR)
            if est.flagged:
                st.markdown(f"**:red[Above the screening threshold]** ({pct(est.threshold)}, the black line). "
                            "In a screening setting this patient would be referred for further tests.")
            else:
                st.markdown(f"**:green[Below the screening threshold]** ({pct(est.threshold)}, the black line).")
            missing = [LABELS[k] for k in defaults if st.session_state[f"in_{k}"] is None]
            if missing:
                st.caption("Not provided, filled in by the model from typical values: " + ", ".join(missing))
            if est.out_of_range:
                st.warning("Outside the range of the training data: " + ", ".join(LABELS[f] for f in est.out_of_range))

        with st.container(border=True):
            st.markdown("##### Why this estimate")
            try:
                import shap

                background = DATA[FEATURES].sample(80, random_state=0)
                explainer = shap.Explainer(
                    lambda d: MODEL.pipeline.predict_proba(pd.DataFrame(d, columns=FEATURES))[:, 1],
                    background, feature_names=FEATURES)
                sv = explainer(MODEL.to_frame(patient), silent=True)
                contrib = pd.Series(sv.values[0], index=FEATURES)[meta["features"]]
                contrib = contrib[contrib.abs().sort_values().index]
                fig = go.Figure(go.Bar(
                    x=contrib.values * 100, y=[LABELS[f] for f in contrib.index], orientation="h",
                    marker_color=["#b8324a" if v > 0 else "#2b8a6e" for v in contrib.values],
                    hovertemplate="%{y}: %{x:+.1f} points<extra></extra>"))
                fig.update_layout(height=330, margin=dict(l=0, r=0, t=4, b=0),
                                  xaxis_title="Effect on estimated risk (percentage points)")
                st.plotly_chart(fig, use_container_width=True, config=NO_BAR)
                st.caption("SHAP values: how much each input moved this estimate compared with an average patient "
                           f"(average estimate {pct(float(sv.base_values[0]))}). Red raises it, green lowers it.")
            except ImportError:
                st.info("Install `shap` to see the explanation.")

# ---------------------------------------------------------------------------- fairness
with tab_fair:
    F = R["fairness"]
    st.write(
        "Each estimate here comes from a model that never saw that patient's hospital (leave one hospital out), at "
        f"the screening threshold of {pct(R['threshold']['value'])}. 95% bootstrap intervals in brackets."
    )
    st.markdown("##### Age: most healthy older patients are wrongly flagged")
    rows = [{"Age group": g, "Patients": r["n"], "With disease": r["n_disease"],
             "Sick patients caught": f"{pct(r['recall'])} ({ci([x * 100 for x in r['recall_ci']], 0)}%)",
             "Healthy patients cleared": f"{pct(r['specificity'])} ({ci([x * 100 for x in r['specificity_ci']], 0)}%)",
             "ROC-AUC": f"{r['auc']:.2f}"} for g, r in F["age_group"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.markdown("##### Sex: assessed only where there are enough women")
    rows = []
    for s, d in F["sex_within_site"].items():
        for g, r in d.items():
            rows.append({"Hospital": SITE_LABELS[s], "Group": g, "Patients": r["n"], "With disease": r["n_disease"],
                         "Healthy": r["n_healthy"],
                         "Sick patients caught": (f"{pct(r['recall'])} ({ci([x * 100 for x in r['recall_ci']], 0)}%)"
                                                  if r["assessable"] else "too few to assess")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.write(
        "A group is assessed only with at least 10 sick and 10 healthy patients. Long Beach VA and Switzerland had "
        "almost no women, so the model cannot be checked for women there. Where it can be checked, the gap between "
        "women and men points in opposite directions in Cleveland and Budapest, with wide intervals: no consistent "
        "sex bias is shown, but none is ruled out either."
    )
    st.image(str(ROOT / "results" / "figures" / "06_fairness.png"), use_container_width=True)
# ---------------------------------------------------------------------------- model card
with tab_card:
    card = ROOT / "MODEL_CARD.md"
    st.markdown(card.read_text() if card.exists() else "MODEL_CARD.md not found.")

# ---------------------------------------------------------------------------- about
with tab_about:
    st.markdown("##### The four hospitals")
    rows = []
    for s in SITE_ORDER:
        p = R["profile"][s]
        rows.append({"Hospital": p["label"], "Patients": p["n"], "Disease rate": pct(p["prevalence"]),
                     "Women": p["n_women"], "Average age": f"{p['age_mean']:.0f}",
                     "Cholesterol missing": pct(p["missing"]["chol"]),
                     "Fluoroscopy (ca) missing": pct(p["missing"]["ca"]),
                     "Thallium scan missing": pct(p["missing"]["thal"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.image(str(ROOT / "results" / "figures" / "01_missing_by_hospital.png"), width=620)
    dq = R["data_quality"]
    st.markdown(
        "##### Data quality\n"
        f"- Cholesterol recorded as 0 (impossible, treated as missing): Switzerland "
        f"{dq['cholesterol_recorded_as_zero']['switzerland']}, Long Beach VA "
        f"{dq['cholesterol_recorded_as_zero']['va_long_beach']}.\n"
        f"- Exact duplicate rows in the UCI files: {dq['duplicate_rows_across_all']} (kept; too few to matter).\n"
        "- The UCI files hold 294 Hungarian and 123 Swiss patients; the 1989 paper describes 425 and 143.\n"
        "- A popular merged 1,190-patient version of these data, used by many 98%-accuracy studies, contains "
        "272 duplicates and missing values set to 0, according to its repository page. This project uses the "
        "original UCI files instead."
    )
    st.markdown(
        "##### Method\n"
        "1. **Missing tests:** four strategies (fill in, fill in with flags, shared inputs, Detrano's one model per "
        "combination of available tests), all with logistic regression.\n"
        "2. **External validation:** train at Cleveland, test unchanged at each other hospital, as in 1989.\n"
        "3. **Leave one hospital out:** train on three hospitals, test on the fourth, for every hospital.\n"
        "4. **Calibration:** average predicted minus actual rate, by hospital and by fifths of predicted risk.\n"
        "5. **Recalibration:** shift the risks to match a local sample of 10, 25 or 50 patients.\n"
        "6. **Fairness:** sick patients caught and healthy patients cleared by age and sex, with bootstrap intervals.\n"
        "7. **Final model:** Random Forest on the 10 shared inputs, trained on all four hospitals; "
        "SHAP explanations.\n\n"
        "Missing values are handled inside each pipeline using the training hospitals only. Intervals are 95% "
        "bootstrap intervals (1,000 resamples). The reporting follows the TRIPOD+AI checklist (docs/TRIPOD_AI.md).\n\n"
        "##### Key references\n"
        "- Detrano R et al. (1989). International application of a new probability algorithm for the diagnosis of "
        "coronary artery disease. *Am J Cardiol* 64:304-310. [doi:10.1016/0002-9149(89)90524-9]"
        "(https://doi.org/10.1016/0002-9149%2889%2990524-9)\n"
        "- Steyerberg EW, Harrell FE (2016). Prediction models need appropriate internal, internal-external, and "
        "external validation. *J Clin Epidemiol* 69:245-247. [doi](https://doi.org/10.1016/j.jclinepi.2015.04.005)\n"
        "- Van Calster B et al. (2019). Calibration: the Achilles heel of predictive analytics. *BMC Med* 17:230. "
        "[doi](https://doi.org/10.1186/s12916-019-1466-7)\n"
        "- Groenwold RHH (2020). Informative missingness in electronic health record systems: the curse of knowing. "
        "*Diagn Progn Res* 4:8. [doi](https://doi.org/10.1186/s41512-020-00077-0)\n"
        "- Collins GS et al. (2024). TRIPOD+AI statement. *BMJ* 385:e078378. "
        "[doi](https://doi.org/10.1136/bmj-2023-078378)\n\n"
        "##### Data\n"
        "Janosi A, Steinbrunn W, Pfisterer M, Detrano R (1988). *Heart Disease*. UCI Machine Learning Repository. "
        "[doi:10.24432/C52P4X](https://doi.org/10.24432/C52P4X) (CC BY 4.0).\n\n"
        "##### Author\n"
        "[Kavya Arunkumar](https://github.com/kavyaarunkumar006-aru). Grew out of an earlier single-hospital team "
        "project built with Kusuma ([kusumalingaraju](https://github.com/kusumalingaraju)) and Moksha "
        "([heart-disease-prediction](https://github.com/kavyaarunkumar006-aru/heart-disease-prediction))."
    )
