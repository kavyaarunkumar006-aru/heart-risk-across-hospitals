"""Run every experiment and save results, figures and the final model.

Usage:  python scripts/run_experiments.py        (about 5 minutes on a laptop)

Outputs
  results/results.json     every number quoted in the README and the app
  results/figures/*.png    charts
  models/final_model.joblib, models/model_meta.json   the model the app and API serve

Sections
  0  Data profile and data-quality audit
  1  Model families: internal vs external validation
  2  Missing tests: four strategies, and the hospital fingerprint
  3  Replication of Detrano et al. (1989)
  4  Why hospitals differ: case mix and test accuracy
  5  Recalibration with a few local patients
  6  Leave one hospital out, screening threshold and fairness audit
  7  Final model and SHAP
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402

from heartrisk.data import COLUMNS, FEATURES, SITE_LABELS, SITES, load_all, missingness_by_site, read_site  # noqa: E402
from heartrisk.evaluate import (  # noqa: E402
    bootstrap_ci,
    internal_cv_predictions,
    metrics_at,
    recalibrate_intercept,
    threshold_for_recall,
    train_predict,
)
from heartrisk.missing import STRATEGY_LABELS, make_strategy, missingness_mask  # noqa: E402
from heartrisk.models import FEATURE_SETS, MODEL_LABELS, SEED, make_model  # noqa: E402

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
MODELS = ROOT / "models"
TARGET_RECALL = 0.90
THRESHOLDS = (0.4, 0.5, 0.6)

# Detrano et al. 1989 (Am J Cardiol 64:304-310), Cleveland discriminant function, all patients:
# average overestimation (abstract) and % correctly classified (Table III, first row per site).
DETRANO_1989 = {
    "hungary": {"overestimation": 0.10, "correct": {0.4: 0.74, 0.5: 0.77, 0.6: 0.82}, "n": 425},
    "va_long_beach": {"overestimation": 0.05, "correct": {0.4: 0.78, 0.5: 0.79, 0.6: 0.79}, "n": 200},
    "switzerland": {"overestimation": -0.07, "correct": {0.4: 0.82, 0.5: 0.81, 0.6: 0.78}, "n": 143},
}

INK, MUTED, GRID = "#1f2933", "#616e7c", "#e4e7eb"
SITE_COLORS = {"cleveland": "#2b6f8f", "hungary": "#c98a1b", "switzerland": "#b8324a", "va_long_beach": "#6b4c9a"}
MODEL_COLORS = {"logistic_regression": "#2b6f8f", "random_forest": "#6b4c9a", "gradient_boosting": "#2b8a6e"}
STRATEGY_COLORS = {"fill_in": "#b8324a", "fill_in_flags": "#c98a1b", "shared_inputs": "#2b6f8f",
                   "pattern_submodels": "#2b8a6e"}
plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
})


def with_ci(y, p, threshold=0.5) -> dict:
    m = metrics_at(y, p, threshold)
    m["auc_ci"] = bootstrap_ci(y, p, "auc")
    m["recall_ci"] = bootstrap_ci(y, p, "recall", threshold=threshold)
    m["specificity_ci"] = bootstrap_ci(y, p, "specificity", threshold=threshold)
    m["calibration_gap"] = m["mean_predicted"] - m["prevalence"]  # >0 overestimates, <0 underestimates
    m["correct_at"] = {str(t): metrics_at(y, p, t)["accuracy"] for t in THRESHOLDS}
    return m


def quintile_gaps(y, p) -> list[float]:
    """Detrano's reliability check: mean predicted minus observed rate in each fifth of predicted risk."""
    f = pd.DataFrame({"y": y, "p": p})
    f["q"] = pd.qcut(f["p"].rank(method="first"), 5, labels=False)
    g = f.groupby("q").agg(p=("p", "mean"), y=("y", "mean"))
    return (g["p"] - g["y"]).round(4).tolist()


def intercept_shift(p_local, y_local) -> float:
    """Logit shift that makes the local patients' mean predicted risk equal their (smoothed) disease rate."""
    target = (np.sum(y_local) + 0.5) / (len(y_local) + 1)
    q = recalibrate_intercept(p_local, target)
    eps = 1e-6
    lp = np.log(np.clip(p_local, eps, 1 - eps) / (1 - np.clip(p_local, eps, 1 - eps)))
    lq = np.log(np.clip(q, eps, 1 - eps) / (1 - np.clip(q, eps, 1 - eps)))
    return float(np.mean(lq - lp))


def shift(p, a):
    eps = 1e-6
    p = np.clip(p, eps, 1 - eps)
    return 1 / (1 + np.exp(-(np.log(p / (1 - p)) + a)))


def save(fig, name):
    fig.savefig(FIGS / name)
    plt.close(fig)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = load_all(RAW)
    sites = list(SITES)
    ext_sites = sites[1:]
    by_site = {s: df[df.site == s].reset_index(drop=True) for s in sites}
    cle = by_site["cleveland"]
    out: dict = {"sklearn_version": sklearn.__version__, "seed": SEED, "target_recall": TARGET_RECALL,
                 "thresholds": list(THRESHOLDS)}

    # ================================================================== 0. Profile and data quality
    miss = missingness_by_site(df)
    out["profile"] = {}
    for s, g in by_site.items():
        out["profile"][s] = {
            "label": SITE_LABELS[s], "n": len(g), "n_disease": int(g.target.sum()),
            "prevalence": float(g.target.mean()), "female_share": float((g.sex == 0).mean()),
            "n_women": int((g.sex == 0).sum()), "n_women_disease": int(((g.sex == 0) & (g.target == 1)).sum()),
            "n_women_healthy": int(((g.sex == 0) & (g.target == 0)).sum()),
            "age_mean": float(g.age.mean()), "typical_angina": float((g.cp == 1).mean()),
            "asymptomatic": float((g.cp == 4).mean()),
            "missing": {f: float(miss.loc[f, s]) for f in FEATURES},
        }
    raw_frames = {s: read_site(RAW / fname, s) for s, fname in SITES.items()}
    raw_all = pd.concat(raw_frames.values(), ignore_index=True)
    out["data_quality"] = {
        "duplicate_rows_within_sites": {s: int(f[COLUMNS].duplicated().sum()) for s, f in raw_frames.items()},
        "duplicate_rows_across_all": int(raw_all[COLUMNS].duplicated().sum()),
        "cholesterol_recorded_as_zero": {s: int((f.chol == 0).sum()) for s, f in raw_frames.items()},
        "blood_pressure_recorded_as_zero": {s: int((f.trestbps == 0).sum()) for s, f in raw_frames.items()},
        "rows_per_site_in_uci_files": {s: len(f) for s, f in raw_frames.items()},
        "rows_per_site_in_detrano_1989": {"cleveland": 303, **{s: v["n"] for s, v in DETRANO_1989.items()}},
    }
    print("Profile:", {s: (v["n"], round(v["prevalence"], 2)) for s, v in out["profile"].items()})

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    m = miss[sites].values * 100
    im = ax.imshow(m, cmap="Reds", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(sites)), [SITE_LABELS[s].replace(" (", "\n(") for s in sites])
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    ax.grid(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.0f}%", ha="center", va="center", fontsize=8,
                    color="white" if m[i, j] > 55 else INK)
    ax.set_title("Missing values by hospital")
    fig.colorbar(im, ax=ax, label="% missing", shrink=0.8)
    save(fig, "01_missing_by_hospital.png")

    # ================================================================== 1. Model families
    out["internal"], out["external"] = {}, {}
    for fs in ["full", "core"]:
        out["internal"][fs], out["external"][fs] = {}, {}
        for name in MODEL_LABELS:
            out["internal"][fs][name] = with_ci(cle.target.values, internal_cv_predictions(make_model(name, fs), cle))
            out["external"][fs][name] = {}
            for s in ext_sites:
                _, p = train_predict(make_model(name, fs), cle, by_site[s])
                out["external"][fs][name][s] = with_ci(by_site[s].target.values, p)

    # ================================================================== 2. Missing tests
    out["missing"] = {"labels": STRATEGY_LABELS, "cleveland_to": {}, "loho": {}}
    preds_cle, preds_loho = {}, {}
    for name in STRATEGY_LABELS:
        out["missing"]["cleveland_to"][name], out["missing"]["loho"][name] = {}, {}
        preds_cle[name] = {}
        for s in ext_sites:
            _, p = train_predict(make_strategy(name), cle, by_site[s])
            preds_cle[name][s] = p
            r = with_ci(by_site[s].target.values, p)
            r["quintile_gaps"] = quintile_gaps(by_site[s].target.values, p)
            out["missing"]["cleveland_to"][name][s] = r
        parts = []
        for s in sites:
            _, p = train_predict(make_strategy(name), df[df.site != s], by_site[s])
            out["missing"]["loho"][name][s] = with_ci(by_site[s].target.values, p)
            parts.append(by_site[s].assign(p=p))
        preds_loho[name] = pd.concat(parts, ignore_index=True)
        res = out["missing"]["loho"][name]
        res["mean_auc"] = float(np.mean([res[s]["auc"] for s in sites]))
        out["missing"]["loho"][name]["mean_abs_gap"] = float(
            np.mean([abs(out["missing"]["loho"][name][s]["calibration_gap"]) for s in sites]))
    print("Missing strategies, LOHO mean AUC:",
          {k: round(v["mean_auc"], 3) for k, v in out["missing"]["loho"].items()})

    # Hospital fingerprint: can the missing-value pattern alone tell which hospital, and whether sick?
    mask = missingness_mask(df)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    site_pred = cross_val_predict(LogisticRegression(max_iter=2000), mask, df.site, cv=cv)
    mask_only_p = cross_val_predict(LogisticRegression(max_iter=2000), mask, df.target, cv=cv,
                                    method="predict_proba")[:, 1]
    mask_loho = []
    for s in sites:
        tr, te = df.site != s, df.site == s
        model = LogisticRegression(max_iter=2000).fit(mask[tr], df.target[tr])
        mask_loho.append(with_ci(df.target[te].values, model.predict_proba(mask[te])[:, 1])["auc"])
    out["missing"]["fingerprint"] = {
        "site_accuracy_from_missingness": float((site_pred == df.site).mean()),
        "site_accuracy_majority_baseline": float(df.site.value_counts(normalize=True).max()),
        "disease_auc_from_missingness_pooled_cv": float(with_ci(df.target.values, mask_only_p)["auc"]),
        "disease_auc_from_missingness_loho": dict(zip(sites, map(float, mask_loho))),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    width = 0.2
    for k, name in enumerate(STRATEGY_LABELS):
        gaps = [out["missing"]["cleveland_to"][name][s]["calibration_gap"] * 100 for s in ext_sites]
        axes[0].bar(np.arange(3) + (k - 1.5) * width, gaps, width, color=STRATEGY_COLORS[name],
                    label=STRATEGY_LABELS[name])
        aucs = [out["missing"]["loho"][name][s]["auc"] for s in sites]
        axes[1].bar(np.arange(4) + (k - 1.5) * width, aucs, width, color=STRATEGY_COLORS[name])
    det = [DETRANO_1989[s]["overestimation"] * 100 for s in ext_sites]
    axes[0].scatter(np.arange(3) + 2 * width + 0.02, det, marker="D", color=INK, zorder=3, label="Detrano 1989")
    axes[0].axhline(0, color=INK, linewidth=0.8)
    axes[0].set_xticks(range(3), [SITE_LABELS[s].replace(" (", "\n(") for s in ext_sites], fontsize=8)
    axes[0].set(ylabel="Average predicted minus actual rate (points)",
                title="Trained at Cleveland: over- or underestimation")
    axes[1].set_xticks(range(4), [SITE_LABELS[s].replace(" (", "\n(") for s in sites], fontsize=8)
    axes[1].axhline(0.5, color=MUTED, linestyle=":", linewidth=1)
    axes[1].set(ylim=(0.4, 1.0), ylabel="ROC-AUC", title="Leave one hospital out: ranking")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.1))
    save(fig, "02_missing_strategies.png")

    # ================================================================== 3. Detrano 1989 replication
    out["detrano"] = {"published": {s: {"overestimation": v["overestimation"],
                                        "correct": {str(t): c for t, c in v["correct"].items()}, "n": v["n"]}
                                    for s, v in DETRANO_1989.items()}}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, s in zip(axes, ext_sites):
        for k, name in enumerate(["fill_in", "pattern_submodels"]):
            gaps = np.array(out["missing"]["cleveland_to"][name][s]["quintile_gaps"]) * 100
            ax.bar(np.arange(1, 6) + (k - 0.5) * 0.38, gaps, 0.38, color=STRATEGY_COLORS[name],
                   label=STRATEGY_LABELS[name])
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set(title=SITE_LABELS[s], xlabel="Fifth of predicted risk (1 = lowest)")
    axes[0].set_ylabel("Predicted minus observed (points)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Calibration by fifths of predicted risk, as in Detrano et al. (1989) Figure 1", y=1.03)
    save(fig, "03_detrano_quintiles.png")

    # ================================================================== 4. Why hospitals differ
    def test_accuracy(g, positive, available):
        g = g[available(g)]
        if len(g) == 0 or g.target.nunique() < 2:
            return None
        pos = positive(g)
        return {"n": int(len(g)), "sensitivity": float(pos[g.target == 1].mean()),
                "specificity": float(1 - pos[g.target == 0].mean())}

    tests = {
        "st_depression_1mm": (lambda g: g.oldpeak >= 1, lambda g: g.oldpeak.notna()),
        "exercise_angina": (lambda g: g.exang == 1, lambda g: g.exang.notna()),
        "thallium_defect": (lambda g: g.thal.isin([6, 7]), lambda g: g.thal.notna()),
    }
    out["why"] = {t: {s: test_accuracy(g, pos, avail) for s, g in by_site.items()} for t, (pos, avail) in tests.items()}

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
    for ax, t, title in [(axes[0], "st_depression_1mm", "Exercise ST depression of 1 mm or more"),
                         (axes[1], "exercise_angina", "Chest pain during exercise")]:
        for k, metric in enumerate(["sensitivity", "specificity"]):
            vals = [(out["why"][t][s] or {}).get(metric, np.nan) for s in sites]
            ax.bar(np.arange(4) + (k - 0.5) * 0.38, vals, 0.38, color=["#2b6f8f", "#9aa5b1"][k], label=metric.title())
        ax.set_xticks(range(4), [SITE_LABELS[s].split(" (")[0] for s in sites])
        ax.set(ylim=(0, 1), title=title)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("The same test means different things at different hospitals", y=1.03)
    save(fig, "04_test_accuracy_by_hospital.png")

    # ================================================================== 5. Recalibration with local patients
    recal_strategy = "shared_inputs"
    rng = np.random.default_rng(SEED)
    out["recalibration"] = {"strategy": recal_strategy, "sizes": [0, 10, 25, 50], "sites": {}}
    for s in ext_sites:
        y = by_site[s].target.values
        p = preds_cle[recal_strategy][s]
        res = {}
        for n in out["recalibration"]["sizes"]:
            gaps, briers = [], []
            for _ in range(200 if n else 1):
                idx = rng.permutation(len(y))
                local, rest = idx[:n], idx[n:]
                q = shift(p[rest], intercept_shift(p[local], y[local])) if n else p[rest]
                gaps.append(abs(q.mean() - y[rest].mean()))
                briers.append(np.mean((q - y[rest]) ** 2))
            res[str(n)] = {"abs_gap_median": float(np.median(gaps)), "abs_gap_p90": float(np.percentile(gaps, 90)),
                           "brier_median": float(np.median(briers))}
        out["recalibration"]["sites"][s] = res

    fig, ax = plt.subplots(figsize=(7, 4))
    sizes = out["recalibration"]["sizes"]
    for s in ext_sites:
        r = out["recalibration"]["sites"][s]
        ax.plot(sizes, [r[str(n)]["abs_gap_median"] * 100 for n in sizes], "o-", color=SITE_COLORS[s],
                label=SITE_LABELS[s])
        ax.fill_between(sizes, 0, [r[str(n)]["abs_gap_p90"] * 100 for n in sizes], color=SITE_COLORS[s], alpha=0.08)
    ax.set(xlabel="Local patients used to recalibrate", ylabel="Calibration error (points)",
           title="How many local patients does a new hospital need?", xticks=sizes)
    ax.legend(frameon=False, fontsize=8)
    save(fig, "05_recalibration.png")

    # ================================================================== 6. LOHO, threshold, fairness
    out["loho"] = {}
    loho_preds = {}
    for name in MODEL_LABELS:
        out["loho"][name], parts = {}, []
        for s in sites:
            _, p = train_predict(make_model(name, "core"), df[df.site != s], by_site[s])
            out["loho"][name][s] = with_ci(by_site[s].target.values, p)
            parts.append(by_site[s].assign(p=p))
        loho_preds[name] = pd.concat(parts, ignore_index=True)
        out["loho"][name]["mean_auc"] = float(np.mean([out["loho"][name][s]["auc"] for s in sites]))
    best = max(MODEL_LABELS, key=lambda n: out["loho"][n]["mean_auc"])
    out["best_model"] = best
    print("Best model (mean leave-one-hospital-out AUC):", best)

    pooled = loho_preds[best]
    oof = internal_cv_predictions(make_model(best, "core"), df)
    threshold = threshold_for_recall(df.target.values, oof, TARGET_RECALL)
    out["threshold"] = {"value": threshold, "chosen_on": "cross-validated predictions, all 4 hospitals",
                        "loho_at_0.5": {s: metrics_at(g.target, g.p, 0.5) for s, g in pooled.groupby("site")},
                        "loho_at_tuned": {s: metrics_at(g.target, g.p, threshold) for s, g in pooled.groupby("site")}}

    pooled["sex_group"] = np.where(pooled.sex == 0, "Women", "Men")
    pooled["age_group"] = pd.cut(pooled.age, [0, 49, 59, 200], labels=["Under 50", "50 to 59", "60 and over"])
    fair = {"note": f"Out-of-hospital predictions (leave one hospital out), {MODEL_LABELS[best]}, "
                    f"threshold {threshold:.2f}.", "age_group": {}, "sex_group": {}, "sex_within_site": {}}
    for col in ["age_group", "sex_group"]:
        for g, part in pooled.groupby(col, observed=True):
            r = with_ci(part.target.values, part.p.values, threshold)
            r["n_disease"] = int(part.target.sum())
            fair[col][str(g)] = r
    for s, part in pooled.groupby("site"):
        fair["sex_within_site"][s] = {}
        for g, sub in part.groupby("sex_group"):
            healthy, sick = int((sub.target == 0).sum()), int(sub.target.sum())
            if healthy >= 10 and sick >= 10:
                r = with_ci(sub.target.values, sub.p.values, threshold)
                r["assessable"] = True
            else:
                r = {"assessable": False}
            r.update({"n": len(sub), "n_disease": sick, "n_healthy": healthy})
            fair["sex_within_site"][s][g] = r
    out["fairness"] = fair

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [3, 2]})
    groups = list(fair["age_group"])
    for k, (metric, color) in enumerate([("recall", "#2b6f8f"), ("specificity", "#b8324a")]):
        vals = [fair["age_group"][g][metric] for g in groups]
        cis = [fair["age_group"][g][f"{metric}_ci"] for g in groups]
        axes[0].bar(np.arange(3) + (k - 0.5) * 0.38, vals, 0.38, color=color,
                    label={"recall": "Sick patients caught", "specificity": "Healthy patients cleared"}[metric],
                    yerr=[[v - c[0] for v, c in zip(vals, cis)], [c[1] - v for v, c in zip(vals, cis)]],
                    capsize=2, error_kw={"elinewidth": 0.8, "ecolor": MUTED})
    axes[0].set_xticks(range(3), [f"{g}\n(n={fair['age_group'][g]['n']})" for g in groups])
    axes[0].set(ylim=(0, 1.05), title="By age")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    labels, vals, cis = [], [], []
    for s in ["cleveland", "hungary"]:
        for g in ["Women", "Men"]:
            r = fair["sex_within_site"][s][g]
            if r.get("assessable"):
                labels.append(f"{SITE_LABELS[s].split(' (')[0]}\n{g}")
                vals.append(r["recall"])
                cis.append(r["recall_ci"])
    axes[1].bar(range(len(vals)), vals, color=["#c98a1b", "#2b6f8f"] * 2,
                yerr=[[v - c[0] for v, c in zip(vals, cis)], [c[1] - v for v, c in zip(vals, cis)]],
                capsize=2, error_kw={"elinewidth": 0.8, "ecolor": MUTED})
    axes[1].set_xticks(range(len(vals)), labels, fontsize=8)
    axes[1].set(ylim=(0, 1.05), title="Sick patients caught, by sex")
    fig.suptitle("Fairness on patients from unseen hospitals (95% CI)", y=1.03)
    save(fig, "06_fairness.png")

    # ================================================================== 7. Final model + SHAP
    final = clone(make_model(best, "core")).fit(df[FEATURES], df.target)
    joblib.dump(final, MODELS / "final_model.joblib")
    ranges = {f: {"min": float(df[f].min()), "max": float(df[f].max()), "median": float(df[f].median())}
              for f in ["age", "trestbps", "chol", "thalach", "oldpeak"]}
    meta = {"model": best, "model_label": MODEL_LABELS[best], "feature_set": "core", "features": FEATURE_SETS["core"],
            "threshold": threshold, "target_recall": TARGET_RECALL,
            "trained_on": {s: out["profile"][s]["n"] for s in sites}, "ranges": ranges,
            "sklearn_version": sklearn.__version__}
    (MODELS / "model_meta.json").write_text(json.dumps(meta, indent=2))

    try:
        import shap

        X = df[FEATURES]
        explainer = shap.Explainer(lambda d: final.predict_proba(pd.DataFrame(d, columns=FEATURES))[:, 1],
                                   X.sample(50, random_state=SEED), feature_names=FEATURES)
        sv = explainer(X.sample(150, random_state=SEED), silent=True)
        core = FEATURE_SETS["core"]
        mean_abs = pd.Series(np.abs(sv.values).mean(axis=0), index=FEATURES)[core].sort_values()
        out["shap_mean_abs"] = mean_abs.sort_values(ascending=False).round(4).to_dict()
        fig, ax = plt.subplots(figsize=(7, 4.4))
        ax.barh(mean_abs.index, mean_abs.values * 100, color="#2b6f8f")
        ax.set(xlabel="Average effect on predicted risk (percentage points)",
               title=f"What the final model relies on ({MODEL_LABELS[best]}, SHAP)")
        save(fig, "07_shap_importance.png")
    except ImportError:
        print("shap not installed; skipping SHAP figure")

    (RESULTS / "results.json").write_text(json.dumps(out, indent=2, default=float))
    print("Saved results/results.json, figures and models/final_model.joblib")


if __name__ == "__main__":
    main()
