# Medical Insurance Charges Prediction (Regression)

Predicting individual medical insurance charges from personal attributes, comparing linear, polynomial and random forest regression models. 

**Key result:** the Random Forest model explained about 89.5% of the variation in charges on unseen test data (R² = 0.895). **Smoking status and age were the strongest predictors** of insurance charges.

## Data
- Medical insurance dataset: 1,338 records, 1,337 after removing one duplicate row
- Features: age, sex, BMI, number of children, smoker status, region
- Target: insurance charges
- No missing values; charges are heavily right-skewed (mean ≈ 13,279 vs median ≈ 9,386)

## Exploratory findings

**Data quality**
- No missing values in any column
- One duplicate record (rows 195 and 581) was found; one copy was removed

**Distributions**
- Age: 18 to 64 (median 39). BMI: 15.96 to 53.13 (median 30.4), with a few high outliers above about 47
- Children: right-skewed, with most policyholders having 0–2
- Charges: heavily right-skewed. The mean (≈ 13,279) is well above the median (≈ 9,386), and the maximum is ≈ 63,770, so a log transform was used for modelling

**Correlations with charges (numerical features)**
- Age: r ≈ 0.30 (weak to moderate positive)
- BMI: r ≈ 0.20 (weak positive)
- Children: r ≈ 0.07 (negligible)

**Charges by group**
- **Smoking has by far the largest effect.** Smokers (274 policies) pay roughly 4× more on average than non-smokers (1,063), about 32,000 vs about 8,400
- **Age:** average charges rise steadily with age, from about 9,400 for ages 18–30 to about 21,000 for ages 60–70
- **BMI:** average charges are higher in higher BMI groups, about 10,000 for BMI 15–25 vs about 17,000 for BMI 35–40
- **Children, sex and region:** no strong pattern; men pay slightly more on average than women, and the southeast has the highest regional average
- **Smoking and BMI are unrelated:** average BMI is almost the same for smokers and non-smokers (≈ 30.7), so BMI does not explain the smoker effect

## Approach
1. **Data checks:** data types, missing values, duplicates and summary statistics
2. **Exploratory analysis:** distributions, correlations, and average charges by age group, BMI group, sex, smoker status and region
3. **Preprocessing in a scikit-learn pipeline:** `StandardScaler` for numerical features and `OneHotEncoder` for categorical features, combined in a `ColumnTransformer`
4. **Target transformation:** `TransformedTargetRegressor` applies a log transform (`log1p`) to charges during training and reverses it automatically when predicting
5. **Models compared:** Linear Regression, Polynomial Regression (degree 2) and Random Forest (200 trees)
6. **Evaluation:** 80/20 train/test split, measured with MAE, RMSE and R² on the original charges scale

## Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 3,755.9 | 7,197.0 | 0.718 |
| Polynomial Regression | 2,576.8 | 4,942.5 | 0.867 |
| **Random Forest** | **2,086.6** | **4,397.1** | **0.895** |

**Random Forest performed best on all three metrics.** It captures the non-linear jump in charges driven by smoking status, which the linear model cannot and the polynomial model only partly can.

## Feature importance: what predicts insurance charges

The Random Forest's feature importances show which factors the best model relies on most to predict charges:

| Rank | Feature | Importance (approx.) |
|---|---|---|
| 1 | Smoker (yes) | 0.43 |
| 2 | Age | 0.38 |
| 3 | BMI | 0.11 |
| 4 | Number of children | 0.05 |
| 5 | Sex (male) | 0.01 |
| 6–8 | Region (northwest, southeast, southwest) | under 0.01 each |

**Smoking status is the strongest single predictor of insurance charges**, followed closely by **age**. Together they account for about 80% of the model's total importance. BMI adds a meaningful but much smaller contribution, while number of children, sex and region contribute very little.

This matches the exploratory analysis: smokers pay roughly 4× more on average, charges rise steadily with age, and sex and region showed only small differences.

*Note: these importances show which features the model relies on for its predictions, not proof that a feature causes higher charges.*

## Model output
The full pipeline (preprocessing + Random Forest) is saved with `joblib` as `best_insurance_model.pkl`, so new raw data can be scored directly with `.predict()` after reloading.

## Tools
Python, pandas, NumPy, scikit-learn, matplotlib, joblib

## How to run
1. Clone this repository
2. Install the packages:
   ```
   pip install pandas numpy scikit-learn matplotlib joblib
   ```
3. Place `Medical_Insurance.csv` in the same folder as the notebook
4. Open `ML_Coursework_2_Question_1.ipynb` in Jupyter or VS Code and run all cells

## Author
Faustinus Anozie · [LinkedIn](https://www.linkedin.com/in/faustinus-anozie-b04aa4190)

