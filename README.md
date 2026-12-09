Hotel Booking Demand: Predicting Booking Cancellations

Data Mining, Final Project. Kazakh-British Technical University (KBTU), Almaty, 2026.

Team

Member	Name	ID	Contribution
Member 1	Niyat Nurdana	23B031385	Data loading, duplicate removal, missing values, outliers, leakage removal, encoding/scaling, stratified split, Dummy and Logistic Regression baseline; report Section 3; README
Member 2	Nurgaliyeva Karakoz	23B031125	EDA, statistical tests (chi-square, ANOVA), feature engineering, feature selection, PCA, KNN, Decision Tree; report Sections 4-5
Member 3	Kenges Aizat	23B031105	Random Forest, XGBoost, imbalance handling, hyperparameter tuning, final test evaluation, feature importance, error analysis; report Section 6
Problem

Hotels lose revenue when guests cancel, especially late, because the room often cannot be resold. This project builds a binary classifier that predicts at booking time whether a reservation will be canceled (is_canceled), so a hotel can plan overbooking, ask for deposits from high-risk bookings and contact those guests in advance.

Research questions:

Which booking characteristics drive cancellation?
Do cancellations differ between the two hotels, and do prices differ between seasons?
Do engineered features improve the models?
Which model best balances precision and recall?
Dataset

Hotel Booking Demand (Antonio, Almeida & Nunes, Data in Brief, 2019): 119,390 bookings x 32 features from two hotels in Portugal (City Hotel and Resort Hotel), arrivals from July 2015 to August 2017.

Link: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

The raw file hotel_bookings.csv is not stored in this repository; download it from the link above. After cleaning: 87,228 rows, 28 features plus the target, 27.5% canceled.

Setup

The project runs in Google Colab (recommended) or in local Jupyter with Python 3.10+.

Required packages: pandas, numpy, matplotlib, seaborn, scipy, scikit-learn >= 1.2, xgboost.

pip install pandas numpy matplotlib seaborn scipy "scikit-learn>=1.2" xgboost
In Colab all packages except xgboost are preinstalled; the notebook installs xgboost itself (%pip install xgboost).

File structure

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
Notebook (Colab): https://colab.research.google.com/drive/1zq652a4ei6Ep94_VkNYSwesvCEJAmpes

Report: https://docs.google.com/document/d/1gOd5doxGTgyNAgb56mgGZ7sRFTQnYUmLN_8-WkSQ_eY/edit?tab=t.0 Presentation: https://www.canva.com/design/DAHclc7TCYs/tbCH5PasJSM6ciwUtY1cpA/edit

Run order

Run DataMining_Final.ipynb from top to bottom in one session (Runtime -> Restart session and run all). Each part uses the files created by the part before it.

Put hotel_bookings.csv in the working directory (Colab: Files panel -> Upload to session storage).
Part 1: data and baseline (cells "1. Load data" to "10. Save cleaned data"). Removes duplicates, handles missing values and outliers, drops leakage columns (reservation_status, reservation_status_date, assigned_room_type), splits the data 60/20/20 (stratified, random_state=42) and trains the Dummy and Logistic Regression baselines. Creates hotel_bookings_clean.csv and baseline_results_val.csv.
Part 2: EDA and features (sections 11-18). Reads hotel_bookings_clean.csv. Descriptive statistics, six plots, chi-square test and ANOVA, eight new features, mutual-information selection, PCA, KNN and Decision Tree. Creates hotel_bookings_fe.csv, selected_features.csv and p2_results_val.csv.
Part 3: ensembles and final evaluation. Reads hotel_bookings_clean.csv, rebuilds the same features, tunes Random Forest and XGBoost on the training split, compares all models on validation, checks feature importance, refits the chosen model on train + validation and evaluates it once on the test set, then analyses errors.
The test set is used only in the last step of Part 3.

Results

Validation metrics (all models use the same split):

Model	F1	ROC-AUC	PR-AUC
Dummy (most frequent)	0.000	0.500	0.275
Logistic Regression (balanced)	0.652	0.854	0.666
KNN, k = 15	0.636	0.857	0.690
Decision Tree	0.674	0.873	0.722
Random Forest	0.675	0.891	0.758
XGBoost	0.714	0.908	0.793
Final model: XGBoost (400 trees, max depth 7, learning rate 0.12, positive-class weight 2.63), chosen by validation F1 from 8 randomized-search configurations with stratified 3-fold cross-validation on the training set. Refitted on train + validation and evaluated once on the test set:

Precision	Recall	F1	ROC-AUC	Average precision
0.635	0.840	0.723	0.911	0.797
Test confusion matrix: 10,329 kept bookings correctly kept, 2,315 false alarms, 770 missed cancellations, 4,032 cancellations detected (about 84%).

Answers to the research questions:

Drivers of cancellation: lead time (median 80 days for canceled vs 37 for kept bookings), deposit type (non-refundable bookings 95.5% canceled), sales channel (online travel agencies 35% vs 13-15% for direct and corporate), guest country and agent, and commitment signals (no booking with a parking request was canceled; more special requests means fewer cancellations).
Hotels and seasons: City Hotel cancels more often than Resort Hotel (30.0% vs 23.6%, chi-square p < 0.001). ADR differs strongly between seasons (ANOVA, F = 4,498.9, p < 0.001); summer is about 80% more expensive than winter.
Engineered features: eight features were added (total_nights, total_guests, is_family, season, adr_per_person, total_cost, prev_cancel_rate, lead_time_log); three of them are in the top 6 by mutual information. 26 of 36 features were kept. PCA did not help (KNN F1 0.622 vs 0.636) and was not used in the final pipeline.
Best model: XGBoost has the best balance of precision and recall (validation F1 0.714 vs 0.652 for the best baseline and 0.674 for the Decision Tree).
Weak spots: last-minute bookings (206 of 313 cancellations missed for bookings made 0-7 days before arrival) and City Hotel (21.8% of kept bookings flagged as cancellations vs 13.5% at the Resort Hotel).

Limitations and future work

Two hotels and a random holdout from the same dataset, so the results may not transfer to other hotels or later periods.
Outlier caps were computed on the full data before the split.
Possible improvements: compute caps on the training data only; evaluate on a chronological holdout; define when the model scores a booking and check that inputs such as booking_changes are available at that moment.
Reproducibility notes

Fixed random seed (random_state=42) everywhere.
Encoders and scalers are fitted on the training split only.
Outlier caps were computed before the split, which is listed as a limitation in the report.
