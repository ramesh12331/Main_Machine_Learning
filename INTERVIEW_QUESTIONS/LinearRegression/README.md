# 📘 Machine Learning Interview Questions & Answers – Regression



\


> Complete interview preparation notes covering Regression concepts, mathematical formulas, Python implementations, and frequently asked interview questions.

---

## 📑 Table of Contents

- [1. Linear Regression](#1-what-is-linear-regression)
- [2. Simple vs Multiple Linear Regression](#2-simple-vs-multiple-linear-regression)
- [3. Slope and Intercept](#3-what-are-slope-and-intercept)
- [4. Residual](#4-what-is-a-residual)
- [5. Ordinary Least Squares](#5-what-is-ordinary-least-squares-ols)
- [6. OLS vs Gradient Descent](#6-difference-between-ols-and-gradient-descent)
- [7. Cost Function and MSE](#7-what-is-a-cost-function-and-mse)
- [8. Gradient Descent](#8-what-is-gradient-descent)
- [9. Regression Evaluation Metrics](#9-regression-evaluation-metrics)
- [10. R² Score](#10-what-is-r²-score)
- [11. Adjusted R²](#11-what-is-adjusted-r²)
- [12. Polynomial Regression](#12-what-is-polynomial-regression)
- [13. Model Training](#13-how-does-modelfit-work)
- [14. Model Prediction](#14-what-is-modelpredict)
- [15. Interview Practice MCQs](#15-interview-practice-mcqs)
- [16. Important Formulas](#16-important-formulas-cheat-sheet)

---

## 1. What is Linear Regression?

\<details>
\<summary>💡 Click to see Answer\</summary>

**Answer:**

Linear Regression is a supervised machine learning algorithm used to predict continuous numerical values by finding the relationship between input features and an output variable.

**Telugu Explanation:**

Input values ఆధారంగా Salary, House Price వంటి continuous numerical outputs predict చేయడానికి Linear Regression ఉపయోగిస్తాం.

**Formula:**

```math
\hat{y} = \beta_0 + \beta_1x
```

**Example:**

- Input: Years of Experience
- Output: Salary

\</details>

## 2. Simple vs Multiple Linear Regression

\<details>
\<summary>💡 Click to see Answer\</summary>

**Answer:**

| Simple Linear Regression | Multiple Linear Regression     |
| ------------------------ | ------------------------------ |
| One input feature        | Two or more input features     |
| One independent variable | Multiple independent variables |
| Simple relationship      | Multiple feature relationships |

**Formulas:**

```math
Simple: \hat{y} = \beta_0 + \beta_1x
```

```math
Multiple: \hat{y} = \beta_0 + \beta_1x_1 + \beta_2x_2
```

**Telugu:** Simple లో ఒక input ఉంటుంది. Multiple లో రెండు లేదా అంతకంటే ఎక్కువ inputs ఉంటాయి.

\</details>

## 3. What are Slope and Intercept?

\<details>
\<summary>💡 Click to see Answer\</summary>

**Answer:**

- **Slope (β₁):** How much the output changes when the input increases by one unit.
- **Intercept (β₀):** Predicted output when the input is zero.

**Formula:**

```math
\hat{y} = \beta_0 + \beta_1x
```

**Example:**

```python
intercept = 2
slope = 1
x = 6

y_pred = intercept + slope * x
print(y_pred)  # 8
```

**Telugu:** X ఒక unit పెరిగితే Y ఎంత మారుతుందో Slope చెబుతుంది.

\</details>

## 4. What is a Residual?

\<details> \<summary>💡 Click to see Answer\</summary>

**Answer:**

A residual is the difference between the actual value and the predicted value.

**Formula:**

```math
Residual = y - \hat{y}
```

**Python:**

```python
import numpy as np

y_actual = np.array([10, 20, 30])
y_pred = np.array([8, 22, 30])

residual = y_actual - y_pred

print(residual)
# [ 2 -2  0]
```

**Telugu:** Actual value నుంచి Predicted value తీసేస్తే Residual వస్తుంది.

\</details>

## 5. What is Ordinary Least Squares (OLS)?

\<details>
\<summary>💡 Click to see Answer\</summary>

**Answer:**

OLS is a mathematical method used to find the best-fitting regression coefficients by minimizing the sum of squared residuals.

**Formula:**

```math
\beta_1 =
\frac{\sum (x_i-\bar{x})(y_i-\bar{y})}
{\sum (x_i-\bar{x})^2}
```

```math
\beta_0 = \bar{y} - \beta_1\bar{x}
```

**Python:**

```python
from sklearn.linear_model import LinearRegression

X = [[1], [2], [3]]
y = [3, 5, 7]

model = LinearRegression()
model.fit(X, y)

print("Slope:", model.coef_)
print("Intercept:", model.intercept_)
```

**Telugu:** Best-fit line కనుగొనడానికి squared errors మొత్తాన్ని minimize చేసే mathematical method OLS.

\</details>

## 6. Difference Between OLS and Gradient Descent

\<details>
\<summary>💡 Click to see Answer\</summary>

| OLS                               | Gradient Descent                |
| --------------------------------- | ------------------------------- |
| Least-squares solution            | Iterative optimization          |
| Finds coefficients mathematically | Updates parameters step by step |
| Commonly used by LinearRegression | Used by SGDRegressor            |
| Minimizes squared errors          | Minimizes a cost function       |

**Gradient Descent Formula:**

```math
\theta_{new} = \theta_{old} - \alpha \frac{\partial J}{\partial \theta}
```

**Telugu:** OLS least-squares solution ద్వారా coefficients కనుగొంటుంది. Gradient Descent repeated updates ద్వారా cost తగ్గిస్తుంది.

\</details>

## 7. What is a Cost Function and MSE?

\<details>
\<summary>💡 Click to see Answer\</summary>

**Answer:**

A cost function measures the overall prediction error of a model.

Mean Squared Error calculates the average of squared differences between actual and predicted values.

**Formula:**

```math
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
```

**Python:**

```python
import numpy as np

y_actual = np.array([10, 20, 30])
y_pred = np.array([8, 22, 27])

mse = np.mean((y_actual - y_pred) ** 2)

print(mse)
# 5.6667
```

**Why square errors?**

Positive and negative errors should not cancel each other. Squaring also penalizes larger errors more heavily.

\</details>

## 8. What is Gradient Descent?

\<details> \<summary>💡 Click to see Answer\</summary>

**Answer:**

Gradient Descent is an optimization algorithm that repeatedly updates model parameters in the direction that reduces the cost function.

**Steps:**

1. Initialize slope and intercept.
2. Calculate predictions.
3. Calculate errors.
4. Calculate gradients.
5. Update parameters.
6. Repeat until the cost approaches a minimum.

**Formula:**

```math
\theta_{new} = \theta_{old} - \alpha \times Gradient
```

**Telugu:** Model error తగ్గించడానికి parameters ని iterations ద్వారా update చేసే algorithm.

\</details>

## 9. Regression Evaluation Metrics

\<details> \<summary>💡 Click to see Answer\</summary>

Evaluation metrics help us understand how well a regression model predicts unseen data.

| Metric | Meaning                      | Purpose                                 |
| ------ | ---------------------------- | --------------------------------------- |
| MAE    | Mean Absolute Error          | Average absolute error                  |
| MSE    | Mean Squared Error           | Penalizes large errors                  |
| RMSE   | Root Mean Squared Error      | Error in original unit                  |
| R²     | Coefficient of Determination | Model performance against mean baseline |

**Python:**

```python
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    r2_score
)

mae = mean_absolute_error(y_actual, y_pred)
mse = mean_squared_error(y_actual, y_pred)
rmse = root_mean_squared_error(y_actual, y_pred)
r2 = r2_score(y_actual, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2:", r2)
```

\</details>

## 10. What is R² Score?

\<details>
\<summary>💡 Click to see Answer\</summary>

**Answer:**

R² measures how well a regression model performs compared with predicting the mean of the target variable.

**Formula:**

```math
R^2 = 1 - \frac{SS_{res}}{SS_{tot}}
```

**Important Points:**

- R² = 1: Perfect predictions.
- R² = 0: Same performance as mean baseline.
- R² < 0: Worse than mean baseline.

**Interview Note:** R² = 0.915 does not mean 91.5% classification accuracy.

\</details>

## 11. What is Adjusted R²?

\<details>
\<summary>💡 Click to see Answer\</summary>

**Answer:**

Adjusted R² modifies R² by accounting for the number of input features and sample size.

**Formula:**

```math
R^2_{adj} =
1 - \frac{(1-R^2)(n-1)}{n-p-1}
```

Where:

- n = Number of samples
- p = Number of input features
- R² = R² score

**Python:**

```python
r2 = 0.9
n = 100
p = 5

adjusted_r2 = 1 - (
    (1 - r2) * (n - 1) / (n - p - 1)
)

print(adjusted_r2)
```

\</details>

## 12. What is Polynomial Regression?

\<details>
\<summary>💡 Click to see Answer\</summary>

**Answer:**

Polynomial Regression models curved relationships between input and output by adding polynomial features such as x².

**Formula:**

```math
\hat{y} = \beta_0 + \beta_1x + \beta_2x^2
```

**Python:**

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

X = [[1], [2], [3], [4]]
y = [1, 4, 9, 16]

poly = PolynomialFeatures(
    degree=2,
    include_bias=False
)

X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly, y)

new_data = poly.transform([[5]])

print(model.predict(new_data))
```

\</details>

## 13. How does model.fit() work?

\<details>
\<summary>💡 Click to see Answer\</summary>

**Answer:**

The `fit()` method trains a machine learning model using training data. It learns the required parameters from the input features and target values.

```python
model.fit(X_train, y_train)
```

**Telugu:** fit() method training dataset ఉపయోగించి model కి patterns నేర్పిస్తుంది.

\</details>

## 14. What is model.predict()?

\<details>
\<summary>💡 Click to see Answer\</summary>

**Answer:**

The `predict()` method uses the trained model to predict outputs for new input data.

```python
y_pred = model.predict(X_test)
```

**Telugu:** Train అయిన model కి కొత్త input ఇచ్చి output predict చేయడానికి ఉపయోగిస్తాం.

\</details>

---

## 15. Interview Practice MCQs

Test your knowledge before attending an interview.

\<details>
\<summary>🧠 Q1. Which metric penalizes larger errors more?\</summary>

- A) MAE
- B) MSE
- C) R²
- D) Adjusted R²

\<details>
\<summary>✅ Show Answer\</summary>

**Correct Answer: B) MSE**

MSE squares errors, giving larger errors a greater penalty.

\</details>
\</details>

\<details>
\<summary>🧠 Q2. Can R² be negative?\</summary>

- A) Yes
- B) No
- C) Always zero
- D) Always one

\<details>
\<summary>✅ Show Answer\</summary>

**Correct Answer: A) Yes**

R² can be negative when model performance is worse than the mean baseline.

\</details>
\</details>

\<details>
\<summary>🧠 Q3. Which algorithm updates parameters iteratively?\</summary>

- A) OLS
- B) Gradient Descent
- C) MAE
- D) RMSE

\<details>
\<summary>✅ Show Answer\</summary>

**Correct Answer: B) Gradient Descent**

It repeatedly updates parameters to reduce cost.

\</details>
\</details>

\<details>
\<summary>🧠 Q4. Which regression models curved relationships?\</summary>

- A) Simple Linear Regression
- B) Multiple Linear Regression
- C) Polynomial Regression
- D) Logistic Regression

\<details>
\<summary>✅ Show Answer\</summary>

**Correct Answer: C) Polynomial Regression**

It creates polynomial features such as x².

\</details>
\</details>

\<details>
\<summary>🧠 Q5. What is the residual formula?\</summary>

- A) Actual + Predicted
- B) Actual - Predicted
- C) Actual × Predicted
- D) Mean of X

\<details>
\<summary>✅ Show Answer\</summary>

**Correct Answer: B) Actual - Predicted**

Residual = y - ŷ

\</details>
\</details>

---

## 16. Important Formulas Cheat Sheet

| Concept               | Formula            |
| --------------------- | ------------------ |
| Simple Regression     | ŷ = β₀ + β₁x       |
| Residual              | y - ŷ              |
| OLS                   | Minimize Σ(y - ŷ)² |
| MSE                   | Mean((y - ŷ)²)     |
| MAE                   | Mean(\|y - ŷ\|)    |
| RMSE                  | √MSE               |
| R²                    | 1 - SSres/SStot    |
| Gradient Descent      | θ - α × Gradient   |
| Multiple Regression   | β₀ + β₁x₁ + β₂x₂   |
| Polynomial Regression | β₀ + β₁x + β₂x²    |

---

## 🎯 Interview Preparation Checklist

- [ ] Explain Linear Regression in your own words.
- [ ] Explain slope and intercept.
- [ ] Calculate residual manually.
- [ ] Understand OLS and Gradient Descent.
- [ ] Implement MSE, MAE and RMSE using NumPy.
- [ ] Explain R² and Adjusted R².
- [ ] Implement Simple Linear Regression using Scikit-learn.
- [ ] Implement Multiple Linear Regression.
- [ ] Implement Polynomial Regression.
- [ ] Practice all interview questions.

---

## 🚀 Next Learning Topics

| No. | Topic                        |
| --- | ---------------------------- |
| 01  | Logistic Regression          |
| 02  | K-Nearest Neighbors (KNN)    |
| 03  | Decision Tree                |
| 04  | Random Forest                |
| 05  | Support Vector Machine (SVM) |
| 06  | Naive Bayes                  |
| 07  | AdaBoost                     |
| 08  | Gradient Boosting            |
| 09  | XGBoost                      |
| 10  | K-Means Clustering           |

---

**⭐ If you find these notes helpful, give this repository a star!**

**Happy Learning & Happy Coding!** 🐍
