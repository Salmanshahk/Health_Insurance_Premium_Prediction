
# Insurance Premium Prediction Project

An end-to-end Machine Learning project that predicts personal health insurance charges based on individual health characteristics and lifestyle habits. This repository contains the complete workflow—from exploratory data analysis (EDA) and feature engineering to model training, evaluation, and an interactive web application.

Project Composition

Insurance-Project/
```
├── app/          # Streamlit web application code and pre-trained model
├── data/         # Original dataset and preprocessed/cleaned datasets
├── doc/          # Detailed project documentation (PDF)
├── src/          # Source scripts for data preprocessing and model training
└── README.md     # Project overview and documentation
```

## Problem Definition 
## Dataset Features

Understanding what drives healthcare costs helps in risk assessment and pricing transparency. This project analyzes a dataset containing the following features:

* Age: Age of the primary insured individual.
* BMI: Body mass index, providing a metric for body fat based on height and weight.
* Children: Number of children/dependents covered by the insurance plan.
* Region: The beneficiary's residential area.
* *Smoker: Smoking status (whether the user smokes or not).
* Charges: Individual medical costs billed by health insurance (Target Variable).



## Exploratory Data Analysis & Insights

### 1. Identifying Outliers and Non-Linear Relationships

Initial data exploration using histograms revealed atypical values (outliers) that fall outside standard norms. Further analysis demonstrated that lifestyle factors introduce distinct trends:

* Smoking Impact: Creating a box-and-whisker plot incorporating smoking status revealed that smoking is the single most influential factors driving up health insurance costs.
* BMI and Smoking Interaction: Individuals who smoke and have a high BMI face significantly steeper insurance charges due to increased health risks. Overall, BMI maintains a linear relationship with predicted insurance costs—as one increases, the other rises proportionally.

### 2. Discovering Hidden Clusters

When comparing age against insurance costs alongside smoking habits, the data naturally separates into 4 distinct patient profiles (clusters):

1. Healthy Non-Smokers: Low medical costs with a steady, linear relationship to age (costs increase proportionally as age rises).
2. Non-Smokers with Significant Health Issues: Higher costs driven by underlying medical conditions despite not smoking.
3. Smokers in Good General Health: Elevated costs driven primarily by smoking habits.
4. Smokers with Serious Medical Problems: The highest cost tier in the dataset.

Key Takeaway: These four clusters can be simplified into two primary risk tiers: less severe conditions versus severe medical conditions. Recognizing this hidden pattern inspired the creation of a new engineered feature to classify users by overall health severity.



## Methodology & Feature Engineering

### Handling Outliers & Creating New Features

Feature engineering—handling missing values, addressing outliers, and creating impactful variables—is critical to model performance.

 Segmented Treatment: The dataset was split into smokers and non-smokers to apply tailored preprocessing strategies to each group.
 Central Limit Theorem: Confidence intervals were established using the Central Limit Theorem to group insurance costs. This allowed us to engineer a new health severity feature (dividing users into moderate vs. severe medical cases), effectively explaining the outliers found during exploration.



## Machine Learning Models & Interpretation

All models were trained using the full set of features. While EDA highlighted `smoker`, `age`, and `bmi` as primary cost drivers, retaining features like `gender` and `region` allows tree-based algorithms to uncover subtle, non-obvious patterns that improve prediction quality. Data rescaling was also applied to support linear modeling.

We built and compared 3 regression algorithms:

### 1. Multiple Linear Regression



Simple linear regression finds the best straight line fitting a dataset using the formula:

$y$ = mx + $b$

* $y$: The target variable to predict (Charges)
* $x$: The predictor variable
* $m$: The weight or coefficient
* $b$: The intercept



Because this problem involves two or more predictor variables, we used Multiple Linear Regression to find the best-fitting hyperplane.

 Pros: Easy to interpret and explain.
 Cons: Requires feature scaling so variables on different numeric ranges can be compared fairly.

### 2. Ensemble Algorithms (Gradient Boosting & XGBoost)



Gradient Boosting and XGBoost build strong predictive models by combining many weaker models (typically decision trees) sequentially. Each new tree corrects errors made by previous ones. A key advantage of XGBoost is GPU support, enabling significantly faster training times.

Hyperparameters Evaluated:

 `max_depth`: Maximum depth of each decision tree (tested at `2` and `3`).
 `n_estimators`: Total number of decision trees (tested from `100` to `1000`).
 `learning_rate`: Step size controlling how much each tree contributes to error correction (set to `0.01`).

---

## Model Optimization & Evaluation

### Balancing Underfitting and Overfitting



 Underfitting: The model is too simple to capture underlying patterns, performing poorly on both training and validation data.
 Perfect Fit: The model generalizes well, delivering strong accuracy on both seen and unseen data.
 Overfitting: The model memorizes training data (including noise and outliers) too closely and fails to generalize to new data.

### Analyzing the Number of Estimators


To prevent overfitting and unnecessary computation, we tracked Mean Squared Error (MSE)—the average squared difference between predicted and actual values—to pinpoint the optimal number of trees where validation error stabilizes.

Gradient Boosting Estimators:
![estimators_gbr](https://user-images.githubusercontent.com/85312561/181408444-955a2740-2592-434e-8450-c8ce9d3cd51f.png)

XGBoost Estimators:
![estimators_xgb](https://user-images.githubusercontent.com/85312561/181408834-48f68c5c-34de-42d3-8aec-73bcf5c5eda4.png)

### Final Model Comparison

![mse_models](https://user-images.githubusercontent.com/85312561/178056954-55d91e56-9771-45f2-b3b3-8fc75d3b7e59.png)

Visual Comparison of Model Predictions:
![models](https://user-images.githubusercontent.com/85312561/178056698-57d2f5ba-b9da-4a95-b899-bc85e9c6c872.png)

While all three models successfully learned the dataset's patterns, XGBoost delivered the lowest Mean Squared Error. Additionally, because tree-based models split data using mathematical inequalities, XGBoost works directly on raw numerical values without requiring feature scaling.

---

## Opening the Black Box: Feature Importance

![shap_values](https://user-images.githubusercontent.com/85312561/178055788-fcbfef46-e695-4b38-9072-ab7d5b4b0799.png)

Using SHAP (SHapley Additive exPlanations) values to interpret model decisions confirms that smoking status and medical problem severity are by far the strongest predictors of health insurance charges.

---

## Results & Conclusion

XGBoost achieved outstanding predictive accuracy and generalized reliably to unseen validation data, confirming why gradient-boosted decision trees are widely favored in industry and competitive data science platforms like Kaggle.

---

## Getting Started

To run the Streamlit web application locally:

1. Clone the repository:

```bash
   git clone <repository-url>
   cd Insurence-Proyect
   ```
Install dependencies:
```bash
   pip install -r requirements.txt
   ```
Launch the application:
```bash
   streamlit run app/main.py
   ```
   