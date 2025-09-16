### README.md


# Chicago Car Crash Cause Prediction

## Project Overview

This repository contains a data science project focused on predicting the **primary contributory cause** of car crashes in Chicago. The goal is to build and evaluate machine learning models that can accurately classify crash incidents based on various features related to the crash, vehicles, and environmental conditions.

The insights from this analysis can be used to:
- Improve urban road safety by identifying high-risk scenarios.
- Assist insurance companies in risk assessment.
- Guide traffic and safety boards for preventive measures.

## Data and Target Variable

The dataset used in this project is sourced from the Chicago Data Portal. The target variable is `primary_cause`, which was grouped into the following categories:
- `Driver Behavior`
- `Traffic Control Violation`
- `Environmental/Road Conditions`
- `Impairment`
- `Other`
- `Distraction`
- `Vehicle Issues`

**Note:** The dataset exhibits a severe class imbalance, with `Driver Behavior` accounting for approximately 81% of the total crashes. This was a primary challenge addressed during modeling.

## Methodology

The project follows a standard machine learning workflow, as detailed in the Jupyter Notebook:

1.  **Data Preprocessing:** The dataset was cleaned, and features were prepared for modeling using `ColumnTransformer` to handle both numerical (`StandardScaler`) and categorical (`OneHotEncoder`) data.
2.  **Addressing Class Imbalance:** Due to the severe imbalance, the `SMOTE` (Synthetic Minority Over-sampling Technique) was used in a pipeline to balance the training data for the Decision Tree and Random Forest models.
3.  **Data Downsampling:** For efficiency with the large dataset (~1.7 million rows), a subset of 500,000 rows was used for the training phase, while the full test set was retained for final, unbiased evaluation.
4.  **Model Building & Evaluation:** Three different models were developed and compared:
    -   **Logistic Regression:** Served as a simple linear baseline model.
    -   **Decision Tree Classifier:** A more complex, non-linear model that was tuned using `RandomizedSearchCV` to meet project requirements.
    -   **Random Forest Classifier:** A powerful ensemble model used as the final and most robust classifier.
5.  **Hyperparameter Tuning:** `RandomizedSearchCV` was used to efficiently find the optimal parameters for the Decision Tree, balancing performance with computational cost.
6.  **Performance Metrics:** Models were evaluated using a comprehensive suite of metrics to handle the multi-class imbalance, including:
    -   Classification Reports (Precision, Recall, F1-score)
    -   Confusion Matrices
    -   ROC Curves and AUC scores

## Key Findings & Conclusions

- The **Logistic Regression** baseline model performed poorly, confirming that simple linear models are insufficient for this problem.
- The **Tuned Decision Tree** showed a significant improvement over the baseline, with an accuracy of 48%. However, it still struggled with the minority classes.
- The **Base Random Forest** model was the clear winner, achieving a remarkable **89% accuracy**. It demonstrated superior performance across all classes, effectively handling the class imbalance and making it the recommended model for deployment.

## How to Run the Project

To run this project, you'll need a Python environment with the required libraries.

### 1. Clone the Repository

```bash
git clone <repository_url>
cd <repository_name>
````

### 2\. Set Up the Environment

It is recommended to use `conda` or `pip` to manage your environment.

**Using `pip`:**

```bash
pip install -r requirements.txt
```

**requirements.txt**

```
pandas
scikit-learn
matplotlib
seaborn
imbalanced-learn
numpy
```

### 3\. Run the Notebook

Launch Jupyter Notebook or JupyterLab from the project directory.

```bash
jupyter notebook
```

Open the main notebook file and run the cells in order. The notebook contains all the code and analysis from the project.

## Author

[William Arasirwa]

```
```