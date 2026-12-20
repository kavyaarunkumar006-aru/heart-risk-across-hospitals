# Heart risk across hospitals: literature review and gaps

*Prepared for the portfolio project `heart-risk-across-hospitals` (UCI heart disease data: Cleveland, Budapest, Zurich and Basel, Long Beach VA).*

## Where the project stands

Cross-hospital validation on these four hospitals is not new: the clinicians who collected the data did exactly that in 1989. A discriminant model built on 303 Cleveland patients was applied to patients in Budapest, Long Beach and Zurich/Basel; it overpredicted disease at the Hungarian and American centres (by about 10% and 5% on average) and underpredicted it in Switzerland by about 7%, and the authors judged it reliable mainly where disease prevalence was intermediate ([Detrano 1989](https://doi.org/10.1016/0002-9149%2889%2990524-9)). Two details of that paper shape this project. First, the 1989 model never imputed missing tests: the authors fitted 352 separate logistic regressions, one for each clinically relevant combination of available inputs, and used whichever matched a patient's data. Second, the Cleveland patients had their exercise, thallium and fluoroscopy results withheld from the treating physicians, whereas at the other three hospitals those results could influence referral for angiography, so referral bias was present only in the test groups; the same exercise test also behaved differently across sites (sensitivity of 1 mm ST depression ranged from 29% in Basel to 66% in Cleveland). The paper reports the share of patients correctly classified at thresholds of 0.4, 0.5 and 0.6 for each test site, which gives a direct 1989 baseline. The patient counts in the UCI files differ from the paper (294 Hungarian and 123 Swiss patients against 425 and 143), so comparisons should be read as approximate. A handful of recent, low-profile studies have repeated the idea with machine learning, either training on three regions and testing on the fourth ([Jin 2024](https://doi.org/10.54097/yb7t2031), not read in full) or training on one merged collection and testing on another, where random forest accuracy reportedly fell from about 93% to about 45% ([anonymous 2026](https://doi.org/10.56726/irjmets101546), not read in full). The project therefore cannot claim to be the first cross-hospital study. Its value lies in doing the evaluation properly and in the parts that the existing work leaves out, set out below.

## What the field usually does

### Pooled data and inflated accuracy

Most machine-learning papers on these data pool all patients and split them at random, which measures performance on hospitals the model has already seen. The closest recent study to this project used all four centres, calibration, subgroup analysis and SHAP, but evaluated with pooled five-fold cross-validation only, did not test on a held-out hospital, did not assess calibration per centre, and lists the absence of external validation as a limitation ([Alisoufi 2026](https://www.isjtrend.com/article_241714_032d434c4f4d0b82aa141910bea80e66.pdf), DOI 10.66224/ist.202603.11.06 could not be checked). The same study reported lower sensitivity in women than in men (0.795 vs 0.858) and the lowest sensitivity at the Swiss centre. Accuracies of 98% are common in this literature. A widely used five-source "comprehensive" version of the data contains 272 duplicate records, with missing values silently set to 0, according to user reports on its repository page ([Siddhartha 2020](https://doi.org/10.21227/dz4t-cm36), dataset record). Work that has tried to reduce the drop in performance between these datasets has mostly reached for resampling and feature engineering on the merged data ([Hasan 2024](https://doi.org/10.7717/peerj-cs.1917), not read in full).

### Validation standards it skips

Methodologists recommend exactly the design the project uses. In a multicentre development sample, leaving one centre out at a time and validating on it ("internal-external cross-validation") is the recommended way to show heterogeneity across centres, with the final model then fitted on all centres ([Steyerberg 2016](https://doi.org/10.1016/j.jclinepi.2015.04.005)). Calibration is the measure most often neglected: calibration-in-the-large is irrelevant at internal validation but highly relevant at external validation, where predicted and observed risks often disagree, and updating the intercept is the first remedy ([Van Calster 2019](https://doi.org/10.1186/s12916-019-1466-7)). The same paper suggests at least 200 patients with and 200 without the event for a precise calibration curve, which no single hospital here reaches, so intercept and slope are the defensible summaries. Current reporting guidance for machine-learning prediction models is the 27-item TRIPOD+AI checklist, which replaced TRIPOD 2015 and has a published correction ([Collins 2024](https://doi.org/10.1136/bmj-2023-078378), not read in full).

## Gaps the project can fill

### Missing values as a hospital fingerprint

The strongest gap is how missing data behave across hospitals. Missingness carries information, and a model that uses missing-indicator variables works only as long as the reasons for not taking a measurement stay the same where it is deployed; the absence of a cholesterol measurement is the illustrative case ([Groenwold 2020](https://doi.org/10.1186/s41512-020-00077-0)). In these data, cholesterol is recorded as 0 for most Swiss patients, and the Swiss hospital also has the highest disease rate, so a model can learn "cholesterol missing, therefore probably sick". The same kind of shortcut has been shown in imaging, where a model sorting patients only by hospital reached an AUC of 0.861 because disease prevalence differed between hospitals, and networks could identify the hospital from the image almost perfectly ([Zech 2018](https://doi.org/10.1371/journal.pmed.1002683), not read in full). A 2026 workshop paper treats missingness patterns as a portable description of hospital practice and shows that grouping conformal prediction by the most shifted missingness indicator roughly halves coverage gaps between subgroups; it was tested on ICU data (eICU and MIMIC-IV), not on these heart data ([You 2026](https://openreview.net/forum?id=h2I7GN4hTh), workshop paper, no DOI). None of the UCI heart studies found here measures this shortcut.

### Fairness by sex and hospital

Sex differences in performance are reported but rarely explained. A review of cardiac machine-learning studies found women under-represented in training data and higher error rates for women that common remedies did not remove ([Straw 2024](https://doi.org/10.2196/46936), not read in full). A comparison across three clinical datasets, including UCI heart disease, attributed most of the variation in sex accuracy gaps to the dataset rather than the algorithm ([Elgendi 2026](https://doi.org/10.1038/s41746-026-02723-1), not read in full). There is a clinical reason for this in these very inputs: exercise ECG and thallium testing are only moderately accurate in women, with pooled exercise-ECG sensitivity of 0.61 and specificity of 0.70 ([Kwok 1999](https://doi.org/10.1016/s0002-9149%2898%2900963-1), not read in full). Reporting sex gaps separately within each hospital, with confidence intervals, and linking them to the input tests, goes beyond the pooled subgroup tables in existing work.

### Calibration updating with little local data

Detrano and colleagues found miscalibration in 1989, and the updating literature says how to fix it, yet no UCI study found here shows how many local patients a new hospital would need to recalibrate a transported model. That is a practical, measurable question the project can answer with its existing pipeline.

## Recommended additions, in order of value

| Rank | Addition | Evidence it answers | Effort |
|---|---|---|---|
| 1 | Frame the study as a replication and extension of Detrano 1989, comparing calibration and percent correctly classified at 0.4, 0.5 and 0.6 with the 1989 figures, and adding Detrano's pattern-submodel approach to missing tests as a comparison arm | Detrano 1989 | Low to medium |
| 2 | Missingness-shortcut experiment: predict the hospital from missingness alone; compare models with and without missing indicators under leave-one-hospital-out | Groenwold 2020, Zech 2018 | Low |
| 3 | Recalibration curve: performance at a new hospital after updating the intercept (and slope) with 10, 25, 50 local patients | Van Calster 2019, Steyerberg 2016 | Medium |
| 4 | Sex gaps within each hospital, with bootstrap intervals, discussed against exercise-test accuracy in women | Kwok 1999, Straw 2024, Alisoufi 2026 | Low |
| 5 | Data-quality audit section (duplicates, zeros as missing) contrasting with inflated-accuracy studies | Siddhartha 2020 record, Alisoufi 2026 | Low |
| 6 | TRIPOD+AI checklist file in the repository | Collins 2024 | Low |
| 7 | Stretch: missingness-aware conformal prediction applied to these hospitals | You 2026 | High |

## Limits of this review

The search covered PubMed, SciSpace, the Lacuna machine-learning index and the web; most of the many applied UCI papers were screened by abstract only, and conference-only reports were not searched separately.
