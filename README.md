<div align="center">

# Hotel Booking Demand
### Predicting Booking Cancellations

**Data Mining · Final Project**
Kazakh-British Technical University (KBTU) · Almaty · 2026

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%E2%89%A51.2-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-final%20model-189FDD)
![Colab](https://img.shields.io/badge/Google%20Colab-ready-F9AB00?logo=googlecolab&logoColor=white)
![Task](https://img.shields.io/badge/task-binary%20classification-6f42c1)

[Notebook](https://colab.research.google.com/drive/1zq652a4ei6Ep94_VkNYSwesvCEJAmpes) ·
[Report](https://docs.google.com/document/d/1gOd5doxGTgyNAgb56mgGZ7sRFTQnYUmLN_8-WkSQ_eY/edit?tab=t.0) ·
[Presentation](https://www.canva.com/design/DAHclc7TCYs/tbCH5PasJSM6ciwUtY1cpA/edit) ·
[Dataset](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)

</div>

---

## Contents

- [Team](#team)
- [Problem](#problem)
- [Dataset](#dataset)
- [Setup](#setup)
- [File structure](#file-structure)
- [Run order](#run-order)
- [Results](#results)
- [Answers to the research questions](#answers-to-the-research-questions)
- [Limitations and future work](#limitations-and-future-work)
- [Reproducibility notes](#reproducibility-notes)

---

## Team

| # | Name | ID | Contribution |
|:-:|---|---|---|
| 1 | Niyat Nurdana | 23B031385 | Data loading, duplicate removal, missing values, outliers, leakage removal, encoding/scaling, stratified split, Dummy and Logistic Regression baseline; report Section 3; README |
| 2 | Nurgaliyeva Karakoz | 23B031125 | EDA, statistical tests (chi-square, ANOVA), feature engineering, feature selection, PCA, KNN, Decision Tree; report Sections 4–5 |
| 3 | Kenges Aizat | 23B031105 | Random Forest, XGBoost, imbalance handling, hyperparameter tuning, final test evaluation, feature importance, error analysis; report Section 6 |

---

## Problem

Hotels lose revenue when guests cancel, especially late, because the room often cannot be resold. This project builds a **binary classifier** that predicts at booking time whether a reservation will be canceled (`is_canceled`). A hotel can use it to plan overbooking, ask high-risk bookings for deposits and contact those guests in advance.

**Research questions**

1. Which booking characteristics drive cancellation?
2. Do cancellations differ between the two hotels, and do prices differ between seasons?
3. Do engineered features improve the models?
4. Which model best balances precision and recall?

---

## Dataset

> **Hotel Booking Demand**: Antonio, Almeida & Nunes, *Data in Brief*, 2019
> <https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand>

| | Raw | After cleaning |
|---|---:|---:|
| Rows | 119,390 | 87,228 |
| Features | 32 | 28 + target |
| Canceled | n/a | 27.5% |
| Hotels | City Hotel, Resort Hotel (Portugal) | |
| Period | July 2015 to August 2017 | |

> [!NOTE]
> The raw file `hotel_bookings.csv` is **not stored** in this repository. Download it from Kaggle using the link above.

---

## Setup

The project runs in **Google Colab** (recommended) or in local Jupyter with **Python 3.10+**.

```bash
pip install pandas numpy matplotlib seaborn scipy "scikit-learn>=1.2" xgboost
```

> [!TIP]
> In Colab all packages except `xgboost` are preinstalled. The notebook installs it itself (`%pip install xgboost`).

---

## File structure

```text
.
├── README.md
├── DataMining_Final.ipynb        # full pipeline, three parts (see run order)
├── hotel_bookings.csv            # raw data, download from Kaggle (not included)
├── hotel_bookings_clean.csv      # created by Part 1 (cleaned data + `split` column)
├── baseline_results_val.csv      # created by Part 1 (baseline metrics on validation)
├── hotel_bookings_fe.csv         # created by Part 2 (data with engineered features)
├── selected_features.csv         # created by Part 2 (features kept after selection)
├── p2_results_val.csv            # created by Part 2 (KNN and Decision Tree metrics)
├── report                        # project report (link or PDF)
└── presentation                  # slides (link or PDF)
```

---

## Run order

Run `DataMining_Final.ipynb` **top to bottom in one session** (*Runtime → Restart session and run all*). Each part uses the files created by the part before it.

**Step 0: Upload the data.** Put `hotel_bookings.csv` in the working directory (Colab: *Files panel → Upload to session storage*).

<details open>
<summary><b>Part 1: Data and baseline</b> (cells "1. Load data" to "10. Save cleaned data")</summary>

- Removes duplicates and handles missing values and outliers
- Drops leakage columns: `reservation_status`, `reservation_status_date`, `assigned_room_type`
- Splits the data **60 / 20 / 20** (stratified, `random_state=42`)
- Trains the **Dummy** and **Logistic Regression** baselines
- Creates `hotel_bookings_clean.csv`, `baseline_results_val.csv`

</details>

<details open>
<summary><b>Part 2: EDA and features</b> (sections 11–18)</summary>

- Reads `hotel_bookings_clean.csv`
- Descriptive statistics, six plots, chi-square test and ANOVA
- Eight new features, mutual-information selection, PCA
- Trains **KNN** and **Decision Tree**
- Creates `hotel_bookings_fe.csv`, `selected_features.csv`, `p2_results_val.csv`

</details>

<details open>
<summary><b>Part 3: Ensembles and final evaluation</b></summary>

- Reads `hotel_bookings_clean.csv` and rebuilds the same features
- Tunes **Random Forest** and **XGBoost** on the training split
- Compares all models on validation and checks feature importance
- Refits the chosen model on train + validation and evaluates it **once** on the test set
- Analyses errors

</details>

> [!IMPORTANT]
> The test set is used **only** in the last step of Part 3.

---

## Results

### Validation metrics

All models use the same split.

| Model | F1 | ROC-AUC | PR-AUC |
|---|:-:|:-:|:-:|
| Dummy (most frequent) | 0.000 | 0.500 | 0.275 |
| Logistic Regression (balanced) | 0.652 | 0.854 | 0.666 |
| KNN, k = 15 | 0.636 | 0.857 | 0.690 |
| Decision Tree | 0.674 | 0.873 | 0.722 |
| Random Forest | 0.675 | 0.891 | 0.758 |
| **XGBoost** | **0.714** | **0.908** | **0.793** |

### Final model: XGBoost

| Hyperparameter | Value |
|---|---|
| Trees | 400 |
| Max depth | 7 |
| Learning rate | 0.12 |
| Positive-class weight | 2.63 |

Chosen by validation F1 from 8 randomized-search configurations with stratified 3-fold cross-validation on the training set. Refitted on train + validation and evaluated once on the test set:

| Precision | Recall | F1 | ROC-AUC | Average precision |
|:-:|:-:|:-:|:-:|:-:|
| 0.635 | **0.840** | **0.723** | **0.911** | 0.797 |

### Test confusion matrix

| | Predicted: kept | Predicted: canceled |
|---|:-:|:-:|
| **Actual: kept** | 10,329 | 2,315 (false alarms) |
| **Actual: canceled** | 770 (missed) | 4,032 |

About **84%** of cancellations are detected.

---

## Answers to the research questions

**1. Drivers of cancellation**
- **Lead time**: median 80 days for canceled bookings vs 37 for kept ones
- **Deposit type**: 95.5% of non-refundable bookings were canceled
- **Sales channel**: online travel agencies 35% vs 13–15% for direct and corporate
- **Guest country** and **agent**
- **Commitment signals**: no booking with a parking request was canceled, and more special requests means fewer cancellations

**2. Hotels and seasons**
- City Hotel cancels more often than Resort Hotel: **30.0% vs 23.6%** (chi-square, p < 0.001)
- ADR differs strongly between seasons (ANOVA, F = 4,498.9, p < 0.001). Summer is about **80% more expensive** than winter.

**3. Engineered features**
- Eight features added: `total_nights`, `total_guests`, `is_family`, `season`, `adr_per_person`, `total_cost`, `prev_cancel_rate`, `lead_time_log`
- Three of them are in the top 6 by mutual information. 26 of 36 features were kept.
- PCA did not help (KNN F1 0.622 vs 0.636) and was not used in the final pipeline.

**4. Best model**
- **XGBoost** has the best balance of precision and recall: validation F1 **0.714**, vs 0.652 for the best baseline and 0.674 for the Decision Tree.

**Weak spots**
- Last-minute bookings: 206 of 313 cancellations were missed for bookings made 0–7 days before arrival
- City Hotel: 21.8% of kept bookings were flagged as cancellations, vs 13.5% at the Resort Hotel

---

## Limitations and future work

**Limitations**
- The data covers two hotels, and the holdout is a random split of the same dataset, so the results may not transfer to other hotels or later periods.
- Outlier caps were computed on the full data before the split.

**Possible improvements**
- [ ] Compute outlier caps on the training data only
- [ ] Evaluate on a chronological holdout
- [ ] Define when the model scores a booking and check that inputs such as `booking_changes` are available at that moment

---

## Reproducibility notes

- Fixed random seed (`random_state=42`) everywhere
- Encoders and scalers are fitted on the training split only
- Outlier caps were computed before the split. This is listed as a limitation in the report.

---

<div align="center">
<sub>Niyat Nurdana · Nurgaliyeva Karakoz · Kenges Aizat · KBTU · Data Mining 2026</sub>
</div>
