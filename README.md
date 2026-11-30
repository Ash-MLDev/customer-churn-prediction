# Customer Churn Prediction

An early learning project: exploratory analysis of 1,000 telecom customers, five classifiers tuned with `GridSearchCV`, and a Streamlit app that predicts churn from four inputs.

**Task:** binary classification · **Data:** a 1,000-row customer churn dataset from Kaggle (age, gender, tenure, monthly charges, contract type, internet service, total charges, tech support, churn) · **Stack:** pandas, matplotlib, seaborn, scikit-learn, Streamlit

## What's in the notebook

1. **EDA:** missing values (297 empty `InternetService`), churn split, monthly charges and tenure by churn, average price by contract type.
2. **Findings:** churners pay more per month on average (76.0 vs 62.5) and have shorter tenure (17.5 vs 30.3 months).
3. **Models** on four features (age, gender, tenure, monthly charges), scaled with `StandardScaler`, 80/20 split:

| Model | Tuning | Test accuracy |
|---|---|---|
| Logistic regression | default | 0.85 |
| KNN | `n_neighbors`, `weights` | 0.84 |
| SVC | `C`, `kernel` → linear, C=0.01 | 0.84 |
| Decision tree | depth, split and leaf sizes | 0.825 |
| Random forest | `n_estimators`, `max_features`, `bootstrap` | 0.84 |

The SVC model is saved as `model.pkl` and used by the app.

## Known limitations (next version)

- **Baseline:** 88.3% of customers in this dataset churned, so always predicting "churn" scores 0.883 accuracy. None of the models beats that. Next version: compare against the majority-class baseline and use ROC-AUC, precision/recall and a cost-based threshold instead of accuracy.
- **Scaling:** the test set is scaled with `fit_transform` instead of `transform` with the training scaler.
- **Split:** no `stratify` or `random_state`, so results vary between runs.
- **Features:** contract type and tech support, the strongest signals in the data, are not used yet.
- **Data:** the dataset looks synthetic (every month-to-month customer churned), so findings may not transfer to a real operator.

## How to run

1. Put the dataset as `customer_churn_data.csv` in the project folder (not redistributed here).
2. `pip install -r requirements.txt`
3. Notebook: open `notebook.ipynb` and run all cells.
4. App (uses the saved `model.pkl` and `scaler.pkl`, no dataset needed): `streamlit run app.py`
