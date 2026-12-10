# Bank Customer Churn Prediction Using Machine Learning

## 1. Project Overview

This project aims to predict whether a bank customer is likely to leave the bank using machine learning algorithms.

Customer churn prediction helps banks identify customers who may leave and take suitable steps to improve customer retention.

The project uses historical customer data and compares three machine learning algorithms:

- Logistic Regression
- Random Forest
- Gradient Boosting

## 2. Project Objectives

- Analyze historical bank customer data.
- Identify factors related to customer churn.
- Perform data cleaning and preprocessing.
- Train machine learning classification models.
- Compare model performance.
- Predict whether a customer may leave the bank.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Visual Studio Code

## 4. Dataset Description

The project uses `Churn_Modelling.csv`.

The dataset contains 10,000 customer records and 14 original columns.

Important features include:

- CreditScore
- Geography
- Gender
- Age
- Tenure
- Balance
- NumOfProducts
- HasCrCard
- IsActiveMember
- EstimatedSalary

**Target variable:** `Exited`

- 0 = Customer stayed
- 1 = Customer left

The columns RowNumber, CustomerId, and Surname are removed during preprocessing because they are identifiers rather than useful predictive features.

## 5. Machine Learning Algorithms

### Logistic Regression
A classification algorithm used to estimate the probability of customer churn.

### Random Forest
An ensemble algorithm that combines multiple decision trees to make predictions.

### Gradient Boosting
An ensemble algorithm that builds models sequentially to improve prediction performance.

## 6. Project Workflow

1. Load the dataset.
2. Explore the data.
3. Check missing values and duplicates.
4. Remove unnecessary columns.
5. Preprocess numerical and categorical features.
6. Split the dataset into training and testing sets.
7. Train the three machine learning models.
8. Evaluate model performance.
9. Compare the algorithms.
10. Save the best-performing model.
11. Predict customer churn.

## 7. Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

The best model is selected based on its F1 score in the current implementation.

## 8. Project Folder Structure

```text
Customer Churn Prediction/
│
├── dataset/
│   └── Churn_Modelling.csv
│
├── outputs/
│   ├── model_comparison.csv
│   ├── model_accuracy.png
│   ├── best_churn_model.pkl
│   └── confusion matrix images
│
├── main.py
├── data_analysis.py
├── data_visualization.py
├── train_models.py
├── predict_churn.py
├── requirements.txt
└── README.md
```

## 9. Installation

Install Python and open the project folder in Visual Studio Code.

Install the required libraries:

```bash
pip install -r requirements.txt
```

## 10. How to Run the Project

Run the main program:

```bash
python main.py
```

To test a customer prediction after the main program has successfully generated the saved model:

```bash
python predict_churn.py
```

## 11. Output

The project generates:

- Customer churn visualizations.
- Model performance comparison.
- Confusion matrices.
- A saved machine learning model.
- Customer churn predictions.

## 12. Conclusion

This project demonstrates how machine learning can be used to predict bank customer churn.

Logistic Regression, Random Forest, and Gradient Boosting are trained and evaluated using historical customer data. Their performance is compared to identify the best model based on F1 score.

The resulting model can help banks identify customers who may leave and support customer retention strategies.

## 13. Future Enhancements

- Use more customer transaction data.
- Improve prediction performance through hyperparameter tuning.
- Develop a web application for customer churn prediction.
- Provide customer retention recommendations.

---

**Project Title:** Bank Customer Churn Prediction Using Machine Learning

**Project Type:** Machine Learning Classification

**Programming Language:** Python
