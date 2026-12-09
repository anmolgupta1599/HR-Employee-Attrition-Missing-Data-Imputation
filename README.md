# HR Employee Attrition: Missing Data Imputation

Handling missing values in an HR attrition dataset with transparent, business-justified imputation methods (manual implementations, no `SimpleImputer` or `KNNImputer`) so a downstream attrition model can be trusted.

## Problem Statement

An HR analytics firm (XYZ Incorp.) is helping a large multinational client reduce employee attrition. The client's HR dataset has significant missing values caused by system integration issues, manual entry errors and survey non-response. Management distrusts "black-box" imputation, so the preprocessing must be **explainable and business-justified**.

Objectives (from `docs/HR_Problem_Statement.pdf`):

1. Profile missing data and reason about its mechanism (MCAR, MAR, MNAR).
2. Apply business-rule imputation, manually implemented.
3. Apply group-wise imputation.
4. Implement KNN imputation from scratch and compare it with median imputation.
5. Evaluate the methods visually and report to the client.

## Dataset

`data/HR-Employee-Attrition-with-missingness.csv`: **1,470 employees x 35 features** (237 with `Attrition = Yes`). It holds demographics, job role and level, income and rates, satisfaction scores, tenure and promotion history. Missing values were injected into 11 columns.

## Missing Data Profile

| Column | Missing | % |
|---|---|---|
| Education | 322 | 21.9% |
| Age | 318 | 21.6% |
| EmployeeNumber | 307 | 20.9% |
| Gender | 306 | 20.8% |
| EmployeeCount | 303 | 20.6% |
| DistanceFromHome | 303 | 20.6% |
| EducationField | 298 | 20.3% |
| EnvironmentSatisfaction | 295 | 20.1% |
| NumCompaniesWorked | 291 | 19.8% |
| MaritalStatus | 283 | 19.3% |
| RelationshipSatisfaction | 272 | 18.5% |

The other 24 columns are complete.

## Methods

| Task | Method | Applied to | Rationale |
|---|---|---|---|
| 2 | Business rule: group **median** by `JobRole` | Age | Age differs by role, so the fill stays realistic |
| 2 | Business rule: group **mode** by `EducationField` | Education | Education level is tied to field of study |
| 2 | Business rule: global **mode** | Gender | Simple, explainable categorical fill |
| 3 | `groupwise_imputation()`: group **mean** by `JobLevel` | MonthlyIncome | Pay follows job level; keeps the pay structure |
| 4 | `manual_knn_impute()`: Euclidean distance, k=5 | Age (using MonthlyIncome, YearsAtCompany) | Similarity-based estimate, written from scratch |
| 4 | Global **median** | Age | Baseline for comparison |

## Results

Remaining missing counts after each method (for the columns each method targets):

| Column | Original | Business Rule | Group-wise | KNN |
|---|---|---|---|---|
| Age | 318 | **0** | 318 | **0** |
| Education | 322 | **0** | 322 | 322 |
| Gender | 306 | **0** | 306 | 306 |

Each method only fills the columns it was designed for. Age was imputed by both the business-rule and KNN methods, and its distributions were compared against the original.

## Screenshots

**Missing data pattern.** Light cells are missing values.

![Missing data heatmap](images/01_missing_data_heatmap.png)

**Age distribution, original vs each imputation method**

![Original vs business rule](images/02_age_original_vs_business_rule.png)
![Original vs KNN](images/03_age_original_vs_knn.png)
![Original vs median](images/04_age_original_vs_median.png)

## Key Findings

- Missingness is widespread: about 19-22% in 11 columns, in patterns rather than purely at random.
- The business report classifies the mechanisms as follows:
  - **MCAR:** manual-entry fields such as Gender.
  - **MAR:** Age, Education and income-type fields, driven by migration and job role or level.
  - **MNAR:** satisfaction survey fields, where dissatisfied employees may skip the survey.
- **Group-based imputation (business rule) keeps the distribution realistic.** Filling with a single global median piles values onto one point, which distorts the Age histogram.
- **KNN adds similarity-based accuracy** but is slower and harder to explain to management.
- **Recommendations:**
  - Use business rules for demographic fields.
  - Use group-wise imputation for pay.
  - Use KNN selectively.
  - Avoid global mean imputation for critical HR variables.

The full memo is in [`docs/Business_Report_Handling_Missing_Data.pdf`](docs/Business_Report_Handling_Missing_Data.pdf).

## Limitations

- In this CSV, `MonthlyIncome`, `JobSatisfaction` and `WorkLifeBalance` have **no** missing values, although the business report discusses them. The group-wise income imputation therefore leaves 0 changes in this dataset. Missing values are concentrated in the 11 columns listed above.
- `EmployeeCount` and `EmployeeNumber` are constant or identifier columns in the original IBM HR dataset, so imputing them has no modelling value.
- The notebook does not yet train an attrition model to measure how each imputation affects predictive performance.

## Project Structure

```
├── data/HR-Employee-Attrition-with-missingness.csv
├── docs/
│   ├── HR_Problem_Statement.pdf
│   └── Business_Report_Handling_Missing_Data.pdf
├── images/                         # charts exported from the notebook
├── notebooks/HR_Attrition_Missing_Data_Imputation.ipynb
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/HR_Attrition_Missing_Data_Imputation.ipynb
```

The notebook was written in Google Colab. Change the `read_csv` path in the first cell to `../data/HR-Employee-Attrition-with-missingness.csv` when running locally.

## Tech Stack

Python, pandas, NumPy, matplotlib, seaborn.
