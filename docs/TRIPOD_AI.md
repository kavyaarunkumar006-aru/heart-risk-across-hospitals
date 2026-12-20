# TRIPOD+AI checklist

Reporting checklist from Collins GS et al. *TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods.* BMJ 2024;385:e078378 ([doi](https://doi.org/10.1136/bmj-2023-078378)). Items are paraphrased; see the paper for the full wording. This project both develops (D) and evaluates (E) a model, so all items apply.

"README" refers to sections of `README.md`; "App" to tabs of the Streamlit app.

| Item | Topic (paraphrased) | Where it is reported |
|---|---|---|
| 1 | Title names a prediction model study, population and outcome | README title and first paragraph |
| 2 | Abstract | README summary at the top |
| 3a | Healthcare context and rationale, with existing models | README "Background"; Detrano et al. 1989 |
| 3b | Target population, intended use and users | MODEL_CARD.md "Intended use" |
| 3c | Known health inequalities between groups | README "Fairness"; women under-represented, exercise tests less accurate in women |
| 4 | Objectives: development, validation or both | README "Research question" |
| 5a | Data sources and their representativeness | README "Data"; App "Data and method" |
| 5b | Dates of data collection | README "Data" (1981 to 1987, per Detrano et al. 1989) |
| 6a | Setting, number and location of centres | README "Data": four hospitals in three countries |
| 6b | Eligibility criteria | README "Data": angiography patients without prior infarction or valve disease |
| 6c | Treatments and how they were handled | Not applicable (diagnostic, cross-sectional); stated in README "Limitations" |
| 7 | Data preparation and quality checks, by group | README "Data quality"; `src/heartrisk/data.py`; `results.json` → `data_quality` |
| 8a | Outcome definition, timing and assessment | README "Data": >50% narrowing on angiography (`num` > 0) |
| 8b | Qualifications of outcome assessors | Reported in Detrano et al. 1989 (cardiologists reading angiograms); cited in README |
| 8c | Blinding of outcome assessment | README "Data": blinded at Cleveland only, per Detrano et al. 1989 |
| 9a | Choice and pre-selection of predictors | README "Methods": the 13 published UCI inputs; 10 shared inputs for the final model |
| 9b | Definition and measurement of predictors | App "Data and method"; README input table |
| 9c | Assessors of subjective predictors | Not reported in the data; noted in README "Limitations" |
| 10 | Sample size and its adequacy | README "Limitations": small sites, few healthy Swiss patients; calibration-curve sample sizes |
| 11 | Handling of missing data | README "Missing tests" (four strategies); `src/heartrisk/missing.py` |
| 12a | How data were used and partitioned | README "Methods": Cleveland to others, leave one hospital out, 5-fold CV |
| 12b | Handling of predictors (scaling, encoding) | `src/heartrisk/models.py`, `src/heartrisk/missing.py` |
| 12c | Model type, building steps, tuning, internal validation | README "Methods"; `src/heartrisk/models.py` |
| 12d | Heterogeneity across clusters (hospitals) | README "Results"; leave one hospital out, per-hospital metrics |
| 12e | Performance measures and plots | README "Methods": AUC, calibration gap, quintile calibration, Brier, recall, specificity |
| 12f | Model updating | README "Recalibration"; `results.json` → `recalibration` |
| 12g | How predictions were calculated for evaluation | `src/heartrisk/evaluate.py`; `scripts/run_experiments.py` |
| 13 | Class imbalance methods | None used; stated in README "Methods" |
| 14 | Approaches to fairness | README "Fairness"; App "Fairness audit" |
| 15 | Model output and thresholds | MODEL_CARD.md "Model": probability plus threshold for 90% recall |
| 16 | Differences between development and evaluation data | README "Why the hospitals differ" |
| 17 | Ethics approval and consent | MODEL_CARD.md "Ethics and data": public de-identified data |
| 18a | Funding | README "Credits": none |
| 18b | Conflicts of interest | README "Credits": none |
| 18c | Protocol | README "Credits": no protocol was prepared |
| 18d | Registration | README "Credits": not registered |
| 18e | Data availability | README "Data": UCI repository, included in `data/raw/` |
| 18f | Code availability | This repository |
| 19 | Patient and public involvement | README "Credits": none |
| 20a | Flow of participants, with and without the outcome | README "Data" table; `results.json` → `profile` |
| 20b | Characteristics by site, including missing data | App "Findings" section 4 and "Data and method"; figure 01 |
| 20c | Comparison of development and evaluation data | App "Findings" section 4 |
| 21 | Participants and events in each analysis | `results.json` (`n`, `prevalence` in every result) |
| 22 | Full model specification for new predictions | `models/final_model.joblib`; FastAPI service in `api/` |
| 23a | Performance with confidence intervals, incl. subgroups | README "Results"; MODEL_CARD.md; App "Fairness audit" |
| 23b | Heterogeneity in performance across clusters | README "Results"; figures 02 and 03 |
| 24 | Results of model updating | README "Recalibration"; figure 05 |
| 25 | Overall interpretation, including fairness | README "Discussion" |
| 26 | Limitations | README "Limitations"; MODEL_CARD.md |
| 27a | Handling poor-quality or missing inputs in use | MODEL_CARD.md; API marks out-of-range inputs; missing inputs allowed |
| 27b | User interaction and expertise needed | MODEL_CARD.md "Intended use": research and teaching only |
| 27c | Next steps for research | README "Next steps" |
