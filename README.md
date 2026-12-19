# Predicting the Primary Cause of Traffic Crashes in Chicago

Given the circumstances recorded in a police crash report (time, location, road and weather conditions, traffic
control, and how the crash unfolded), can we predict the **category of the crash's primary contributory cause**?

This project frames that question for Chicago's road-safety stakeholders and builds a leakage-free multi-class
model. It then uses the model to estimate the likely causes of the ~45% of crashes recorded as
*"UNABLE TO DETERMINE"*.

> **Version 2.** This is a rebuild of an earlier bootcamp version of the project.
> See [What changed from Version 1](#what-changed-from-version-1) for why the old headline result (89% accuracy)
> was not real.

---

## Business problem

Chicago records ~110,000 police-reported crashes a year. For each one, the officer assigns a primary contributory cause.
These causes inform the City's *Vision Zero* road-safety plan, engineering priorities and enforcement campaigns.
**About 45% of crashes have no informative cause** ("unable to determine" or "not applicable").

| Stakeholder | Use |
|---|---|
| CDOT / Vision Zero analysts | Estimate the cause mix of undetermined crashes by area or period; target interventions |
| Police crash-reporting QA | Flag reports whose recorded cause looks inconsistent with the circumstances |
| Road-safety researchers | Understand which circumstances distinguish each type of driver error |

---

## Data

**Source:** City of Chicago Data Portal, [*Traffic Crashes – Crashes*](https://data.cityofchicago.org/d/85ca-t3if)
(dataset `85ca-t3if`). One row per crash.

The data is **not included in the repository**. To reproduce:
1. Open the dataset page → **Export → CSV**, with no filters applied (about 700 MB, about 1.1M crashes).
2. Save it in `data/`, keeping the default file name (`Traffic_Crashes_-_Crashes_YYYYMMDD.csv`). The notebook picks
   up the most recent file.

**Scope used:** crashes from **1 January 2019** onward. Citywide reporting began in September 2017, and three
crash-type codes were introduced in 2019. That leaves **469,824 crashes with an informative cause**. The 396,648
undetermined crashes are kept separately for the estimation use case.

The *Vehicles* and *People* tables are not used in this version.

---

## Target: 8 cause groups

The ~38 detailed causes are grouped by **crash mechanism**, so that each group has a recognisable footprint in the data:

| Group | Examples | Share |
|---|---|---|
| Yield / Turning | failing to yield, improper turning | 27% |
| Following / Speed | following too closely, failing to reduce speed, speeding | 24% |
| Lane / Passing | improper overtaking, improper lane usage, wrong way | 17% |
| Other Driver Error | driving skills/experience, reckless driving | 9% |
| Backing | improper backing | 6% |
| Signal / Sign Violation | disregarding signals, stop signs, other signs | 6% |
| Environment / Vehicle | weather, vision obscured, road defects, vehicle equipment | 6% |
| Impairment / Distraction | alcohol/drugs, physical condition, phone use, distraction | 4% |

---

## Approach

**`notebook/index.ipynb`: problem framing, cleaning, EDA**
- **Audit:** column-by-column audit, then a leakage review of every column. Injuries, damage, tow status and the
  secondary cause are excluded as outcomes or labels decided together with the target.
- **Rule-based cleaning:** invalid speed limits and coordinates become missing; Y/N checkboxes become 0/1; rare
  categories are merged by domain meaning, with every mapping checked to be complete; date-field consistency is checked.
  No data-learned statistics are used, so the rules are safe to apply before the split.
- **Time-based split:** **train = 2019–2023** (292,818 crashes), **test = 2024 onward** (177,006 crashes).
  The EDA uses the training period only.
- **Outputs:** `data/processed/crashes_clean.parquet`, `crashes_undetermined.parquet` and `data_dictionary.csv`.

**`notebook/modeling.ipynb`: modeling and evaluation**
- **Pipelines:** all imputation, encoding and scaling happen inside scikit-learn pipelines, refitted on each training fold.
- **Validation:** cross-validation **by year** (train on earlier years, validate on the next).
- **Models:** dummy baselines → logistic regression → `HistGradientBoostingClassifier` (native categorical support),
  tuned with randomised search.
- **Imbalance:** `class_weight="balanced"` for every model (no SMOTE).
- **Metrics:** primary metric **macro-F1**; also balanced accuracy, per-class precision/recall, and a normalised
  confusion matrix.
- **Robustness checks:** ablations (without crash type, without report context, without location), on-scene vs desk
  reports, performance by year, and permutation importance.
- **Estimation model:** a separate unweighted model, checked on the test set, estimates the cause mix of undetermined
  crashes.

---

## Results

**Test set: crashes from 2024 onward, never used for any modeling decision**

| Model | Macro-F1 | Balanced accuracy | Accuracy |
|---|---|---|---|
| Dummy: most frequent class | 0.055 | 0.125 | 28.4% |
| Dummy: stratified random | 0.125 | 0.125 | 18.3% |
| Logistic regression | 0.454 | 0.513 | 52.5% |
| **Gradient boosting (tuned)** | **0.466** | **0.519** | **53.7%** |

**Per class (gradient boosting, test set):**

| Cause group | Precision | Recall | F1 |
|---|---|---|---|
| Following / Speed | 0.79 | 0.63 | 0.70 |
| Yield / Turning | 0.66 | 0.54 | 0.59 |
| Lane / Passing | 0.54 | 0.57 | 0.55 |
| Backing | 0.37 | 0.70 | 0.48 |
| Signal / Sign Violation | 0.36 | 0.74 | 0.48 |
| Environment / Vehicle | 0.42 | 0.46 | 0.44 |
| Impairment / Distraction | 0.23 | 0.39 | 0.29 |
| Other Driver Error | 0.29 | 0.14 | 0.19 |

### Key findings
1. **The model clearly beats the baselines on future crashes,** with about 4× the macro-F1 of random guessing. The test
   score (0.466) is close to cross-validation (0.480), so there's no sign of overfitting.
2. **Mechanical causes are predictable; driver-state causes are not.** Rear-end, backing, sideswipe and turning causes
   are learned well. Impairment, distraction and general driver error leave little trace in the crash report.
3. **How the crash happened (`first_crash_type`) carries most of the signal.** Without it, macro-F1 falls from 0.47
   to 0.30.
4. **Tuning barely helped** (0.479 → 0.480). The limit is the information in the data, not the model.
5. **The main confusion is *yield/turning* vs *signal/sign violation*.** Telling them apart needs to know who had the
   right of way, which the report doesn't record.
6. **Desk reports are biased.** Crashes reported by the drivers themselves record impairment or distraction for
   2% of crashes, against 7% for on-scene reports.
7. **Undetermined crashes (2024+) are estimated to involve more backing (11% vs 6%) and fewer yield/turning and
   signal violations** than labelled crashes. That's consistent with unwitnessed parked-car hits and hit-and-runs.
   These are indicative estimates: they can't be checked against true labels.

### Recommendations
- **Use the model for aggregate estimates** (cause mix by period, district or corridor), not to assign a cause to
  individual crashes.
- **Improve right-of-way recording** at intersections, where the data runs out.
- **Analyse cause trends separately** for on-scene and desk reports.

### Limitations and next steps
- Labels are officers' or drivers' judgments; desk reports carry a self-reporting bias.
- **Most promising next step:** add driver and vehicle features from the *People* and *Vehicles* tables, aggregated
  to one row per crash. Exclude fields that restate the cause (`DRIVER_ACTION`, `BAC_RESULT`, `CELL_PHONE_USE`, …).
- Also: per-class probability calibration, per-class decision thresholds, and SHAP explanations for report QA.

---

## What changed from Version 1

| Version 1 | Version 2 |
|---|---|
| Crashes joined to Vehicles **twice** (the People file path pointed at the Vehicles file): ~3 rows per crash | Crashes table only; one row per crash |
| Random train/test split, so copies of the same crash landed in both. The Random Forest's "89%" was memorisation | Time-based split; no crash in both sets |
| One "Driver Behavior" class held 81% of the data; always guessing it already scored 81.6% | 8 mechanism-based groups (largest 27%) |
| SMOTE on one-hot encoded data | Class weights, applied the same way to every model |
| Accuracy and weighted F1 as headline metrics | Macro-F1 and balanced accuracy against dummy baselines |
| Unmapped categories became NaN and were silently dropped | Every mapping checked for completeness |
| Day of week mapped as 1 = Monday | Verified against the crash date: 1 = Sunday |
| Imputation computed on the full dataset before the split | All data-dependent steps inside pipelines |

---

## Repository structure

```
├── data/                          # not tracked: raw CSV goes here
│   └── processed/                 # created by index.ipynb
├── models/                        # not tracked: created by modeling.ipynb
├── notebook/
│   ├── index.ipynb                # 1. problem framing, cleaning, EDA
│   └── modeling.ipynb             # 2. modeling and evaluation
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run

```bash
git clone https://github.com/Arasirwa/chicago-crash-cause-prediction.git
cd chicago-crash-cause-prediction
pip install -r requirements.txt
# download the Crashes CSV into data/ (see "Data" above)
cd notebook
jupyter lab
```

Run `index.ipynb` first (about 1 minute), then `modeling.ipynb` (about 40 minutes on a laptop; most of it is the
hyperparameter search). Developed with Python 3.13 and scikit-learn 1.7.

## License
MIT. See [LICENSE](LICENSE).
