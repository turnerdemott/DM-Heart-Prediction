# Predicting Heart Disease from Clinical and Lifestyle Risk Factors

**Turner DeMott & Iid Maxamuud — Texas Christian University**

A data mining project that predicts whether a patient has heart disease from 13 clinical and lifestyle measurements. It compares three baseline classifiers (Logistic Regression, KNN, Naive Bayes) with four tree-based models (Decision Tree, Random Forest, AdaBoost, XGBoost). Each model goes through its own hyperparameter studies. The project also compares feature-importance measures and analyses errors, decision thresholds and subgroup performance.

## Repository contents

| Path | Description |
|---|---|
| [Heart_Disease_Prediction.ipynb](Heart_Disease_Prediction.ipynb) | The full pipeline, from data loading to the final test-set evaluation |
| [HDP.csv](HDP.csv) | Dataset: 500,000 patients, 13 features + binary target |
| [figures/](figures/) | Every plot (`.png`) and summary table (`.csv`) the notebook produces |

## Dataset

`HDP.csv` has 500,000 rows and no missing values. The target, `Heart_Disease`, is positive for about 22% of patients.

| Feature | Type |
|---|---|
| Age, Resting_Blood_Pressure, Cholesterol, Max_Heart_Rate, Oldpeak | continuous |
| Sex, Fasting_Blood_Sugar, Exercise_Induced_Angina, Smoking, Diabetes, Obesity | binary |
| Chest_Pain_Type, Resting_ECG | categorical codes |
| **Heart_Disease** | target (0/1) |

## Pipeline

![Pipeline](figures/pipeline_diagram.png)

1. **Data quality and statistics (Parts 1–2).** The notebook checks for missing values, class balance and IQR outliers. It then runs point-biserial correlations for continuous features and chi-square tests for categorical features.
2. **Feature engineering and selection (Part 3).** Categorical features with chi-square p > 0.05 are dropped: `Sex`, `Chest_Pain_Type` and `Resting_ECG`. Two features are added:
   - `Risk_Factor_Count` = Smoking + Diabetes + Obesity + Exercise_Induced_Angina + Fasting_Blood_Sugar (0–5)
   - `CardioLoad_Index` = (Cholesterol / 100) × (Resting_Blood_Pressure / 100)

   This gives **12 final features** ([figures/final_features.csv](figures/final_features.csv)).
3. **Split (Part 4).** The data is split 80 / 10 / 10 into train, validation and test sets, stratified on the target. Hyperparameters are confirmed with stratified 5-fold CV.
4. **Leakage checks, class weighting and scaling (Parts 5–6).** Class imbalance is handled with `class_weight`, `sample_weight` or `scale_pos_weight`, depending on the model. Standardization is fit on the training set only and used for LR, KNN and NB.
5. **Models (Parts 8–14).** Each model is tuned on the validation set. For speed, the tree-model sweeps use a 100k-row tuning subsample.
6. **Feature-selection measures (Part 15).** Gini and entropy split criteria are compared, along with several importance measures: filter measures (correlation, mutual information), impurity-based MDI, XGBoost gain/weight/cover and permutation importance. A top-k feature-selection study follows.
7. **Final evaluation (Part 16).** The held-out test set is used only here. This part covers ROC/PR curves, confusion matrices, error analysis, a decision-threshold sweep chosen on the validation set, and performance by age group and sex.

## Results (held-out test set, 50,000 patients)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Fit time (s) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.872 | 0.651 | 0.888 | 0.751 | 0.954 | 1.3 |
| KNN (k = 11, distance) | 0.969 | 0.953 | 0.900 | 0.926 | 0.995 | 1.6 |
| Naive Bayes | 0.881 | 0.720 | 0.741 | 0.730 | 0.931 | 0.1 |
| Decision Tree | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.4 |
| Random Forest | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 18.7 |
| AdaBoost | 0.999 | 0.997 | 1.000 | 0.999 | 1.000 | 41.8 |
| XGBoost | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 84.5 |

Full metrics: [figures/final_results.csv](figures/final_results.csv). Chosen hyperparameters: [figures/chosen_hyperparameters.csv](figures/chosen_hyperparameters.csv).

![Test metric comparison](figures/test_metric_comparison.png)

**Key findings**
- The tree-based models separate the classes almost perfectly. None of them misses a sick patient in the test set, and Random Forest and XGBoost make no errors at all. This suggests the dataset is close to rule-generated, with sharp thresholds that axis-aligned splits can learn exactly.
- The linear and probabilistic baselines reach ROC-AUC 0.93–0.95 but miss 11–26% of sick patients. KNN is much stronger (F1 0.93), but predicting 50k patients takes about 29 s.
- The engineered `Risk_Factor_Count` is the most important feature under nearly every importance measure (it ranks #1 for every measure except XGBoost gain, where it is #2). Performance is identical across age groups and between sexes ([figures/subgroup_performance.csv](figures/subgroup_performance.csv)).

## Running the notebook

**Requirements:** Python 3.9+ and

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn xgboost jupyter
```

**Locally:** run the notebook from the repository root. It reads `HDP.csv` and writes figures to `figures/`. To use a dataset stored elsewhere, set `HDP_PATH`:

```bash
HDP_PATH=/path/to/HDP.csv jupyter notebook Heart_Disease_Prediction.ipynb
```

**Google Colab:** the notebook mounts Google Drive and expects the data at `MyDrive/HDP/HDP.csv`. Figures are saved to `MyDrive/HDP/figures`.

**Configuration** (top of Part 0):

| Setting | Default | Meaning |
|---|---|---|
| `RANDOM_STATE` | 42 | Seed for every split and model |
| `TUNE_SAMPLE` | 100,000 | Training rows used for tree-model parameter sweeps (`None` = all 400k, much slower) |
| `N_JOBS` | -1 | CPU cores used (all) |

The KNN K-sweep and the AdaBoost/XGBoost studies are the slowest parts of the run.
