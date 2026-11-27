# SupplyRisk 360 · Academic demonstration script (≈ 12 minutes)

**Before the session**
1. Open `reports/figures/` in one window. Have Power BI Desktop open with the built report, or the `powerbi_preview_*.png` images if the report isn't built yet.
2. Open `notebooks/` in JupyterLab (`jupyter lab`). The notebooks are already executed, so there's no waiting.
3. Keep `docs/leakage_audit.md` ready for questions.

---

## 1 · The problem (1 min)
> "Supply chain teams find out about disruptions after they happen. SupplyRisk 360 is an early-warning layer. It scores risk *before* dispatch, shows how risk moves over time, and explains every score in plain language."

Show **page 01 · Executive Risk Overview**: the four KPIs, the trend, the risk-tier donut and the computed insight cards.

## 2 · Three datasets, kept separate (1 min)
> "We use three public datasets for three different questions: shipment disruption, late delivery and supplier risk. They are never merged and their scores are never compared, because the populations and base rates differ. Two of them are synthetic or simulated, and every chart says so."

Point at the **SIMULATED** chips and the footer notes.

## 3 · Data integrity: the part most projects skip (3 min)
Open **notebook 01** and show `01_global_leadtime_leakage.png`:
> "Lead time looks like a great predictor, but disrupted shipments take about twice as long per kilometre in every mode. It is measured *after* the outcome, so using it would be cheating. We excluded it."

DataCo: show the crosstab where `Delivery Status` gives away the label exactly.

CaSRA: logit R² = 0.9994.
> "The risk score is a formula of its own row, so we predict *tomorrow* instead."

Open **notebook 03**, the naive-window cell:
> "Even history features leak if you are careless. A plain 30-day rolling rate would have used outcomes that weren't known yet: 38.8% of them on Global. Our features only count outcomes that were already known, verified by brute force."

## 4 · Temporal intelligence (1 min)
**Page 02.** Explain the rolling 7- and 30-day rates: rates are hidden where a window holds fewer than 20 shipments, and the quarter and weekday views are flat.
> "We report a flat result as flat."

## 5 · Models and honest evaluation (2.5 min)
**Page 05.** For each task, show the selected model, its test ROC-AUC with a 95% CI, and PR-AUC against the base rate.
- Everything was selected on validation; test data was scored once.
- Threshold: Youden's J, because F1 degenerates to "flag everything" when most records are positive.
- Imbalance chart: SMOTE runs only inside training.
- Baseline vs temporal features: say honestly where history helped and where it didn't.

Numbers to quote (test period):
- **Global:** Logistic Regression, ROC-AUC 0.807 [0.777–0.833]. *"Remove weather and it falls to 0.612, so the model leans on one field whose timing the publisher doesn't document. We report that ourselves."*
- **DataCo:** XGBoost, ROC-AUC 0.781 [0.776–0.786], precision 90% at 60% recall. *"Narrow interval: 26k test orders."*
- **CaSRA:** Logistic Regression, ROC-AUC 0.767 [0.658–0.862]. *"Wide interval: only 90 test supplier-days. It's a screening signal."*
- **History features:** no gain on synthetic Global, neutral on DataCo. *"An honest null result."*

## 6 · Explainability for executives (2 min)
**Page 06.** Cover the global importance chart, the history-vs-record attribution, the high-risk table with plain-English drivers, and the waterfall for one record.
> "SHAP tells us how the model uses each factor, not what *causes* a disruption."

## 7 · Supplier and network views (1 min)
**Page 03:** supplier ranking and trends (simulated), plus carrier, weather and geopolitical indicators.
**Page 04:** the lane matrix and high-risk routes.

## 8 · Close (30 s)
> "Everything is reproducible: one command, `python run_pipeline.py`, rebuilds the notebooks, models, exports and previews, with tests guarding against leakage."

---

## Likely examiner questions

| Question | Answer |
|---|---|
| Why not a random train/test split? | Random splits let the model learn from the future. We split by calendar day and purge rows whose outcomes weren't yet known at each boundary. |
| Why is accuracy not higher? | Leakage fields were removed on purpose, and the Global and CaSRA data are synthetic. Including DataCo's `Delivery Status` would give ~100% accuracy, which would be meaningless. |
| Did SMOTE touch the test set? | No. It sits inside the imblearn pipeline, so it only runs in `fit`. Test `tests/test_leakage.py::test_smote_only_resamples_during_fit` checks this. |
| Why XGBoost for SHAP if another model won? | Exact TreeSHAP gives contributions in probability points, which executives can read. Notebook 05 shows the performance gap is small. |
| Is weather really known before dispatch? | The publisher doesn't say. We state the assumption, and notebook 05 shows performance without it. |
| How was the Power BI report built? | It is generated from code as a Power BI Project (TMDL model + PBIR pages), then refreshed and checked in Power BI Desktop. Every KPI matches the Python results. |
