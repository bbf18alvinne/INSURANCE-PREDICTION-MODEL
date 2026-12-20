# 🛡️ Insurance Pricing Forecast Using XGBoost Regressor

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7.6-brightgreen.svg)](https://xgboost.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-orange.svg)](https://scikit-learn.org/)

## 📊 Executive Summary & Business Context
Insurance companies operate on the fundamental principle of risk pooling, collecting premiums to cover future medical liabilities, property damages, and valid claims. To maintain long-term solvency and profitability, actuarial pricing models must accurately forecast expected payouts while remaining competitive. Traditional manual premium calculation methods are labor-intensive, prone to human error, and struggle to capture complex, non-linear interactions across diverse policyholder attributes.

This project implements an end-to-end machine learning pipeline designed to predict individual healthcare costs (`charges`). By transitioning from traditional statistical methods to a hyperparameter-tuned **XGBoost Regressor** wrapped in a **Scikit-Learn Pipeline**, we effectively model high-dimensional feature interactions—such as the compounding effect of high Body Mass Index (BMI) among smokers—drastically reducing prediction error.

---

## 🎯 Project Objectives & Problem Statement
The primary goal is to build an automated, scalable regression model that accurately forecasts healthcare charges based on demographic and behavioral features. 

### Why Machine Learning?
Given the intricate relationships between continuous health metrics (like age and BMI) and categorical risk factors (like smoking status and region), manual heuristic tables fail to optimize pricing. Machine learning algorithms uncover hidden patterns within historical claims data, allowing for dynamic, data-driven underwriting.

### Evaluation Metrics
To align optimization with financial impact, we utilize:
* **Root Mean Square Error (RMSE):** Our primary evaluation metric. By squaring residual errors before averaging, RMSE heavily penalizes large miscalculations—critical for preventing severe underpricing of high-risk claims.
* **Mean Absolute Error (MAE):** Provides an intuitive baseline of the average absolute dollar deviation per policyholder.
* **R² Score:** Quantifies the proportion of variance in healthcare charges explained by our feature set.

---

## 📂 Dataset Overview & Data Dictionary
The model is trained on a comprehensive dataset of 1,338 policyholder records containing zero missing values, ensuring robust baseline integrity without imputation bias.

| Feature | Data Type | Description |
| :--- | :--- | :--- |
| **age** | Integer | Age of primary beneficiary (18 to 64 years). |
| **sex** | Categorical | Gender of primary beneficiary (female, male). |
| **bmi** | Float | Body mass index; objective weight-to-height ratio ($kg/m^2$). |
| **children** | Integer | Number of dependents covered by insurance. |
| **smoker** | Categorical | Primary smoking status (yes, no). |
| **region** | Categorical | Residential area in the US (northeast, northwest, southeast, southwest). |
| **charger** | Float (Target) | Individual medical costs billed by health insurance. |

---

## 🔬 Exploratory Data Analysis (EDA) & Statistical Insights
Our exploratory phase utilized interactive visualizations (`Plotly`) and rigorous statistical testing to validate assumptions prior to modeling:

1. **Severe Skewness in Target:** The target variable (`charges`) displays strong right-skewness. To stabilize variance and satisfy normality assumptions for linear modeling, a **Yeo-Johnson Power Transformer** was applied.
2. **Categorical Association (Chi-Squared Test):** A $\chi^2$ test of independence revealed a statistically significant correlation between `sex` and `smoker` ($p = 0.0065$).
3. **Group Variance (ANOVA Test):** Analysis of Variance confirmed significant variance in BMI across different geographic regions ($p = 1.88 \times 10^{-24}$) and extreme variance in charges driven by smoking status ($p = 8.27 \times 10^{-283}$).
4. **Non-Linear Interactions:** Bivariate scatter plotting highlighted distinct cost clusters: non-smokers under age 50 consistently maintained costs below \$10,000, whereas smokers with a BMI exceeding 30 formed a high-cost cohort strictly exceeding \$30,000.

---

## ⚙️ Methodology & Pipeline Architecture

### 1. Data Preprocessing & Leakage Prevention
To strictly prevent data leakage, categorical variables were processed using **One-Hot Encoding** (`category_encoders`). The encoder was fitted exclusively on the training partition ($67\%$ split) before transforming the holdout test set ($33\%$).

### 2. Baseline Modeling
A Multiple Linear Regression model was established as an interpretable benchmark. To address heteroscedasticity, sample weights scaled to the minimum charge were injected during training.

### 3. Advanced Non-Linear Optimization
To capture non-linear dimensions, we deployed an **XGBoost Regressor** integrated within a unified Scikit-Learn Pipeline alongside **Recursive Feature Elimination (RFE)**. Hyperparameter optimization was conducted via **BayesSearchCV** ($75$ iterations, $3$-fold cross-validation), dynamically searching across:
* `rfe__n_features_to_select`: Optimal subset of predictive features.
* `xgb__n_estimators`: Number of sequential gradient boosted trees.
* `xgb__max_depth`: Controls tree complexity and overfitting risk.
* `xgb__learning_rate`: Step size shrinkage used to prevent overfitting.
* `xgb__gamma`: Minimum loss reduction required to make a further partition.
* `xgb__reg_lambda`: L2 regularization term on weights.

---

## 📈 Model Performance & Comparative Results

The implementation of gradient boosted trees coupled with Bayesian optimization yielded a massive performance leap over the linear baseline.

### Performance Matrix Comparison

| Model Architecture | Train RMSE | Test RMSE | Train MAE | Test MAE | Test R² |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline Linear Regression** | \$5,964.03 | \$5,752.48 | \$4,583.19 | \$4,534.42 | 0.7742 |
| **Tuned XGBoost Pipeline** | \$4,235.81 | **\$4,452.64** | \$2,364.58 | **\$2,499.24** | **0.8647** |

### Key Takeaways
* **Error Reduction:** Test RMSE dropped significantly from \$5,752.48 to \$4,452.64, representing an approximate **22.6% improvement** in predictive accuracy on unseen data.
* **Generalization:** R² improved from $0.774$ to $0.865$, confirming that the pipeline successfully captures the variance driven by high-risk policyholder attributes without overfitting.

---

## 🤝 Stakeholder Translation & Business Impact
To bridge the gap between complex statistical outputs and executive decision-making, model errors were translated into intuitive business key performance indicators:
* **Precision Pricing:** Approximately **70.36%** of all model predictions on the holdout test set fall strictly within **\$2,000** of the actual incurred healthcare charges.
* **Controlled Variance:** Over **52.71%** of predictions maintain an error margin within **\$20\%$** of the true billing cost.

### Operational Applications
1. **Dynamic Underwriting:** Enables real-time risk scoring during policy application, adjusting premium tiers dynamically based on multi-variable risk profiles.
2. **Fraud Detection Integration:** Establishes accurate expected cost baselines, allowing claims auditing units to instantly flag anomalous billing submissions deviating beyond acceptable confidence intervals.

---

## 🛠️ Tech Stack & Dependencies
* **Core Language:** Python 3.10
* **Data Manipulation:** Pandas, NumPy
* **Statistical Analysis:** SciPy, Statsmodels
* **Machine Learning:** Scikit-Learn (v1.5.2), XGBoost, Scikit-Optimize (BayesSearchCV), Category Encoders
* **Visualization:** Plotly, Matplotlib

---

## 🚀 Setup & Execution Instructions

### Prerequisites
Ensure your local environment or cloud instance (e.g., Google Colab) meets the dependency requirements:
```bash
pip install numpy pandas plotly scikit-learn==1.5.2 scikit-optimize statsmodels category_encoders xgboost nbformat matplotlib
