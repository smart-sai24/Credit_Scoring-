# Credit Scoring Model

A machine learning project that predicts an individual's creditworthiness using financial history, debt behavior, payment reliability, and credit utilization data.

The project compares multiple classification algorithms and evaluates them using standard credit-risk model metrics such as Precision, Recall, F1-Score, ROC-AUC, Accuracy, and Confusion Matrix.

## Objective

The objective of this project is to build a classification-based credit scoring model that can estimate whether an applicant is creditworthy or not.

This type of model can support financial institutions, lending platforms, and credit analysts by helping assess repayment risk from historical financial attributes.

## Key Features

- Financial feature engineering from income, debt, credit usage, and payment history
- Classification using Logistic Regression, Decision Tree, and Random Forest
- Model evaluation with Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix
- Automatic best-model selection based on ROC-AUC score
- Synthetic dataset generation when no custom dataset is provided
- Saved trained model artifact for reuse

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib

## Project Structure

```text
.
|-- README.md
|-- requirements.txt
|-- data/
|   |-- sample_credit_data.csv
|-- src/
|   |-- credit_scoring_model.py
|-- artifacts/
|   |-- best_credit_scoring_model.joblib
```

## Dataset

You can use your own dataset by placing a CSV file at:

```text
data/credit_data.csv
```

If this file is not available, the script automatically creates a sample dataset at:

```text
data/sample_credit_data.csv
```

### Required Columns

| Column | Description |
| --- | --- |
| `age` | Applicant age |
| `income` | Annual income |
| `total_debt` | Total outstanding debt |
| `credit_limit` | Total available credit limit |
| `credit_used` | Amount of credit currently used |
| `num_open_accounts` | Number of active credit accounts |
| `missed_payments` | Number of missed payments |
| `last_12_months_on_time_payments` | Number of on-time payments in the last 12 months |
| `employment_years` | Years of employment history |
| `bankruptcies` | Number of bankruptcy records |
| `creditworthy` | Target variable: `1` for creditworthy, `0` for not creditworthy |

## Feature Engineering

The model creates additional financial-risk indicators from the original dataset:

- `debt_to_income_ratio`
- `credit_utilization_ratio`
- `payment_reliability`
- `delinquency_pressure`
- `available_credit`

These features help the models better capture repayment capacity, borrowing pressure, and payment behavior.

## Models Used

The following classification algorithms are trained and compared:

| Model | Purpose |
| --- | --- |
| Logistic Regression | Strong baseline model for binary classification |
| Decision Tree | Interpretable rule-based classifier |
| Random Forest | Ensemble model for stronger predictive performance |

## Evaluation Metrics

The project evaluates each model using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- Classification Report

ROC-AUC is used to select the best-performing model because it measures how well the model separates creditworthy and non-creditworthy applicants.

## Installation

Clone or download the project, then install the required dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

Run the training script:

```bash
python src/credit_scoring_model.py
```

The script will:

1. Load `data/credit_data.csv` if available
2. Generate `data/sample_credit_data.csv` if no dataset is found
3. Create engineered financial features
4. Train Logistic Regression, Decision Tree, and Random Forest models
5. Print model performance metrics
6. Save the best model

## Output

After execution, the best trained model is saved at:

```text
artifacts/best_credit_scoring_model.joblib
```

The console output includes:

- Engineered feature list
- Performance metrics for each model
- Confusion matrix
- Classification report
- Best selected model
- Saved model path

## Sample Result

Using the generated sample dataset, the best model selected during testing was:

```text
Best Model: Logistic Regression
ROC-AUC: 0.727
```

Note: Results may change when using a real-world dataset.

## Future Improvements

- Add hyperparameter tuning with GridSearchCV or RandomizedSearchCV
- Include cross-validation for more stable evaluation
- Add model explainability using SHAP or feature importance plots
- Build a web interface for applicant credit prediction
- Add support for categorical features such as education, occupation, and loan purpose

## Conclusion

This project demonstrates a complete credit scoring workflow, including data preparation, feature engineering, model training, evaluation, and model persistence. It can be extended further for real-world credit-risk analysis and financial decision-support systems.
