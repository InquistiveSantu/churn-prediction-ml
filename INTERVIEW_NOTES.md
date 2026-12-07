# Interview Notes: Telecom Customer Churn Prediction

Simple, plain-English explanations you can use in a fresher AI/ML Engineer interview.

---

## 1. Key Concepts Explained Simply

### Why do we do a Train/Test Split?
If we test a model on the exact same data it studied from, it will just memorize the answers and look artificially smart. Splitting the data (80% for training, 20% for testing) lets us check how well the model performs on **new, unseen customers** — just like in the real world.

### What is Overfitting?
Overfitting happens when a model memorizes the training data too closely (including noise and random quirks) instead of learning the general pattern. An overfitted model gets near-100% accuracy on training data but performs poorly on test data.

### Precision vs. Recall (in this project)
- **Precision** answers: *"Out of all the customers the model predicted would churn, how many actually churned?"*
  - High precision means fewer false alarms (we don't waste discount offers on happy customers).
- **Recall** answers: *"Out of all the customers who actually churned, how many did our model catch?"*
  - High recall means we miss fewer leaving customers. In churn prediction, **recall is very important** because losing a customer usually costs more than giving a small retention discount.

### Why did we choose these 2 models?
1. **Logistic Regression**: Simple, fast, and easy to explain. It is a great **baseline model** for binary classification (`Yes`/`No`).
2. **Random Forest**: Combines many decision trees together. It can capture non-linear relationships (like combinations of tenure, contract, and charges) and gives us **feature importance** scores.

### What do our results mean?
- **Logistic Regression**: Accuracy = **78.75%**, Precision = **62.06%**, Recall = **51.60%**
- **Random Forest**: Accuracy = **78.54%**, Precision = **62.68%**, Recall = **47.59%**
- Both models get almost the same accuracy (~79%).
- However, **Logistic Regression has higher recall (51.6% vs 47.6%)**, meaning it catches more of the customers who actually leave (193 out of 374 churners in the test set, compared to 178 for Random Forest).
- Top features from Random Forest (`TotalCharges`, `MonthlyCharges`, `tenure`, `InternetService_Fiber optic`, `PaymentMethod_Electronic check`) and our EDA charts show that **newer customers, high monthly bills, and month-to-month contracts** are the biggest churn drivers.

---

## 2. 8 Likely Interview Questions & Short Answers

**Q1: Walk me through your Churn Prediction project.**
> "I built a binary classification project on the IBM Telco Customer Churn dataset (7,043 rows). After cleaning `TotalCharges` and dropping `customerID`, I did EDA with 3 charts, one-hot encoded categorical columns, split the data 80/20, and trained Logistic Regression and Random Forest. Both achieved ~79% accuracy, with Logistic Regression achieving higher recall (51.6%)."

**Q2: Why did you convert `TotalCharges` to numeric and drop 11 rows?**
> "`TotalCharges` was loaded as text (`str`) because 11 new customers had blank spaces instead of numbers. I used `pd.to_numeric(..., errors='coerce')` to turn blanks into `NaN`, and dropped those 11 rows since 11 out of 7,043 is less than 0.2% of the data."

**Q3: Why did you drop `customerID`?**
> "`customerID` is just a unique ID for each row. It has no pattern that helps predict whether a customer will leave, and keeping it would just add noise."

**Q4: Why did you use `pd.get_dummies(..., drop_first=True)`?**
> "ML models need numbers, not text like `'Month-to-month'` or `'Male'`. `get_dummies()` converts categories into 0/1 columns. `drop_first=True` removes one redundant column per category to avoid duplicate information (multicollinearity)."

**Q5: What does `random_state=42` do?**
> "It fixes the random seed so that every time we run the notebook, `train_test_split` and `RandomForestClassifier` produce the exact same split and results."

**Q6: Why didn't you just use Accuracy to pick the best model?**
> "In churn data, most customers do *not* churn (~73% stayed, ~27% left). Even a dummy model that always predicts 'No' would get 73% accuracy. That's why we also check **Precision**, **Recall**, and the **Confusion Matrix** to see how well we catch actual churners."

**Q7: Looking at your Confusion Matrix for Logistic Regression `[[915, 118], [181, 193]]`, what do the 4 numbers mean?**
> "- `915` (True Negatives): Stayed, and we predicted Stayed.\n- `118` (False Positives): Stayed, but we predicted Churn.\n- `181` (False Negatives): Left, but we missed them (predicted Stayed).\n- `193` (True Positives): Left, and we correctly caught them."

**Q8: If you had more time, how would you improve this project?**
> "I would handle class imbalance (e.g., `class_weight='balanced'`), scale numeric features for Logistic Regression, and try gradient boosting models like XGBoost or LightGBM with cross-validation."

