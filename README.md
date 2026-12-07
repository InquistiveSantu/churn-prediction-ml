# Telecom Customer Churn Prediction

A beginner-friendly machine learning project to predict whether a telecom customer will leave (**churn**) or stay, built with clean, easy-to-explain Python code.

## Problem Statement
Telecom companies lose revenue when customers cancel their subscriptions (churn). Predicting which customers are likely to leave helps the company offer timely discounts or better plans to retain them.

## Dataset
- **Source**: [IBM Telco Customer Churn Dataset](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)
- **Location**: `data/Telco-Customer-Churn.csv`
- **Size**: 7,043 rows and 21 columns (7,032 rows after cleaning 11 missing `TotalCharges` entries).
- **Target column**: `Churn` (`Yes` / `No`).

## Project Steps
1. **Load Data**: Inspect first rows, shape, and column types.
2. **Data Cleaning**: Convert `TotalCharges` to numeric, drop 11 rows with missing values, and drop `customerID`.
3. **Exploratory Data Analysis (EDA)**: Plot Churn count, Churn by Contract type, and Monthly Charges vs Churn.
4. **Encoding**: Map `Churn` to `1`/`0` and one-hot encode categorical columns using `pd.get_dummies()`.
5. **Train/Test Split**: Split data 80% train (5,625 rows) and 20% test (1,407 rows) with `random_state=42`.
6. **Model Training**: Train Logistic Regression and Random Forest classifiers.
7. **Evaluation**: Compare Accuracy, Precision, Recall, and Confusion Matrices.
8. **Feature Importance**: Identify the top 5 most important features from Random Forest.
9. **Conclusion**: Summarize findings in plain English.

## Results
| Model | Accuracy | Precision | Recall |
| :--- | :---: | :---: | :---: |
| **Logistic Regression** | 0.7875 | 0.6206 | 0.5160 |
| **Random Forest** | 0.7854 | 0.6268 | 0.4759 |

- **Top 5 Important Features (Random Forest)**: `TotalCharges`, `MonthlyCharges`, `tenure`, `InternetService_Fiber optic`, and `PaymentMethod_Electronic check`.
- **Key Takeaway**: Both models achieve ~79% accuracy. Logistic Regression has slightly higher recall (51.6%), meaning it catches more customers who actually leave.

## How to Run
1. Clone the repository and open the project folder:
   ```bash
   git clone https://github.com/InquistiveSantu/churn-prediction-ml.git
   cd churn-prediction-ml
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On macOS/Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
3. Launch Jupyter Notebook and open `churn_prediction.ipynb`:
   ```bash
   jupyter notebook churn_prediction.ipynb
   ```
4. Run all cells from top to bottom.
