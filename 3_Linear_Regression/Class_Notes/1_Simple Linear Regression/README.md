Ramesh, Machine Learning నేర్చుకునేటప్పుడు **formula గుర్తుపెట్టుకోవడం కంటే, ఆ formula ఎందుకు వచ్చింది, ఏ problem solve చేస్తుంది, code లో ఎలా ఉపయోగిస్తాం** అనేది చాలా ముఖ్యం.

ఇకపై ప్రతి mathematical formula ని ఈ 7 steps లో నేర్చుకుందాం.

| Step | Learning Method                            |
| ---- | ------------------------------------------ |
| 01   | What? — Formula అంటే ఏమిటి?                |
| 02   | Why? — ఎందుకు ఉపయోగిస్తాం?                 |
| 03   | Formula — Mathematical equation            |
| 04   | Symbols — ప్రతి symbol అర్థం               |
| 05   | Manual Calculation — చేతితో లెక్కించడం     |
| 06   | Python — Library లేకుండా implement చేయడం   |
| 07   | Scikit-learn — Library లో ఎలా ఉపయోగిస్తాం? |

మీరు ఇచ్చిన regression notes ఆధారంగా ఇప్పుడు formulas ని ఒకదానితో మరొకటి connect చేస్తూ నేర్చుకుందాం.

# **📘 Regression – Mathematical Intuition & Python Implementation**

## **📌 1. Simple Linear Regression Equation**

### **What is it?**

**Simple Linear Regression uses a straight-line equation to predict a numerical output using one input feature.**

### **Why do we use it?**

Input value ఆధారంగా output value predict చేయడానికి ఉపయోగిస్తాం.

### **Mathematical Formula**

\\[ \boxed{\hat{y}=\beta_0+\beta_1x} \\]

| Symbol        | Name            | Meaning                                     |
| ------------- | --------------- | ------------------------------------------- |
| \\(x\\)       | Input           | మనం ఇచ్చే value                             |
| \\(y\\)       | Actual value    | అసలు value                                  |
| \\(\hat{y}\\) | Predicted value | Model predict చేసిన value                   |
| \\(\beta_0\\) | Intercept       | Starting value                              |
| \\(\beta_1\\) | Slope           | Input ఒక unit పెరిగితే output ఎంత మారుతుంది |

### **🧪 Example**

| Experience (X) | Salary in Lakhs (y) |
| -------------- | ------------------- |
| 1              | 3                   |
| 2              | 4                   |
| 3              | 5                   |
| 4              | 6                   |
| 5              | 7                   |

ఈ dataset ని observe చేస్తే experience ఒక సంవత్సరం పెరిగినప్పుడు salary ఒక లక్ష పెరుగుతుంది.

```
Experience increases by 1
           |
           v
Salary increases by 1 Lakh
```

అందువల్ల ఈ dataset కి:

- Slope = 1
- Intercept = 2

\\[ \hat{y}=2+1x \\]

6 years experience ఉన్న వ్యక్తికి salary predict చేద్దాం.

\\[ \hat{y}=2+(1\times6) \\]

\\[ \boxed{\hat{y}=8} \\]

Predicted Salary = ₹8 Lakhs.

### **💻 Python Implementation**

```
# Model parametersintercept = 2slope = 1# Inputx = 6# Linear Regression formulay_pred = intercept + slope * xprint(y_pred)
```

Output:

```
8
```

### **Scikit-learn Implementation**

```
import pandas as pdfrom sklearn.linear_model import LinearRegressionX = pd.DataFrame({"Experience": [1, 2, 3, 4, 5]})y = [3, 4, 5, 6, 7]model = LinearRegression()model.fit(X, y)print("Slope:", model.coef_)print("Intercept:", model.intercept_)new_data = pd.DataFrame({"Experience": [6]})print(model.predict(new_data))
```

Output (approximately):

```
Slope: [1.]
Intercept: 2.0
[8.]
```

### **Formula vs Code**

| Mathematical Formula           | Python Code               |
| ------------------------------ | ------------------------- |
| \\(\beta_0\\)                  | `model.intercept_`        |
| \\(\beta_1\\)                  | `model.coef_`             |
| \\(x\\)                        | `new_data`                |
| \\(\hat{y}=\beta_0+\beta_1x\\) | `model.predict(new_data)` |

### **Interactive Formula Understanding**

### **Linear Regression Formula Simulator**

Input (Experience)

**5 years**

Intercept (β₀)

**2**

Slope (β₁)

**1**

\\[ \hat{y}=2+(1\times5) \\]

Predicted Salary

# **₹7 Lakhs**

Reset example

Slope, Intercept values మార్చి చూడండి. Formula prediction ని ఎలా change చేస్తుందో అర్థమవుతుంది.

## **📌 2. Residual (Error) Formula**

### **What is it?**

**Residual is the difference between the actual value and the predicted value.**

### **Why do we use it?**

Model prediction ఎంత తప్పుగా ఉందో తెలుసుకోవడానికి ఉపయోగిస్తాం.

### **Formula**

\\[ \boxed{e=y-\hat{y}} \\]

| Symbol        | Meaning         |
| ------------- | --------------- |
| \\(e\\)       | Residual        |
| \\(y\\)       | Actual value    |
| \\(\hat{y}\\) | Predicted value |

### **Manual Calculation**

| Actual Salary | Predicted Salary | Residual |
| ------------- | ---------------- | -------- |
| 10            | 8                | 2        |
| 20            | 22               | -2       |
| 30            | 30               | 0        |

First record:

\\[ e=10-8=2 \\]

Second record:

\\[ e=20-22=-2 \\]

### **Visual Understanding**

### **Python Implementation**

```
import numpy as npy_actual = np.array([10, 20, 30])y_pred = np.array([8, 22, 30])# Residual formularesidual = y_actual - y_predprint(residual)
```

Output:

```
[ 2 -2  0]
```

### **Real ML Code**

```
y_pred = model.predict(X_test)residual = y_test - y_pred
```

**Purpose:** Model ఎక్కడ ఎక్కువ predict చేసింది, ఎక్కడ తక్కువ predict చేసింది అనేది తెలుసుకోవచ్చు.

## **📌 3. Ordinary Least Squares (OLS)**

### **What is it?**

**OLS is a mathematical method used to find the best slope and intercept by minimizing the sum of squared errors.**

### **Why do we use it?**

మనకు regression equation తెలుసు.

\\[ \hat{y}=\beta_0+\beta_1x \\]

కానీ slope, intercept values ఎలా వస్తాయి?

వాటిని calculate చేయడానికి OLS ఉపయోగిస్తాం.

```
Training Data
      |
      v
      OLS
      |
      +-- Find Slope
      |
      +-- Find Intercept
      |
      v
Best-Fit Line
```

### **Step 1 — Dataset**

| X | y |
| - | - |
| 1 | 3 |
| 2 | 5 |
| 3 | 7 |

### **Step 2 — Calculate Mean**

Mean formula:

\\[ \bar{x}=\frac{\sum x_i}{n} \\]

\\[ \bar{x}=\frac{1+2+3}{3}=2 \\]

\\[ \bar{y}=\frac{3+5+7}{3}=5 \\]

### **Step 3 — Calculate Slope**

\\[ \boxed{ \beta_1= \frac{\sum(x_i-\bar{x})(y_i-\bar{y})} {\sum(x_i-\bar{x})^2} } \\]

### **Formula Symbols**

| Symbol        | Meaning            |
| ------------- | ------------------ |
| \\(x_i\\)     | Individual X value |
| \\(y_i\\)     | Individual y value |
| \\(\bar{x}\\) | Mean of X          |
| \\(\bar{y}\\) | Mean of y          |
| \\(\sum\\)    | Sum of all values  |

### **Manual Calculation**

| X         | y | X − X̄ | y − ȳ | Product | (X − X̄)² |
| --------- | - | ------ | ----- | ------- | --------- |
| 1         | 3 | -1     | -2    | 2       | 1         |
| 2         | 5 | 0      | 0     | 0       | 0         |
| 3         | 7 | 1      | 2     | 2       | 1         |
| **Total** |   |        |       | **4**   | **2**     |

\\[ \beta_1=\frac{4}{2}=2 \\]

**Slope = 2**

### **Step 4 — Calculate Intercept**

\\[ \boxed{\beta_0=\bar{y}-\beta_1\bar{x}} \\]

Substitute values:

\\[ \beta_0=5-(2\times2) \\]

\\[ \boxed{\beta_0=1} \\]

### **Step 5 — Final Regression Equation**

\\[ \boxed{\hat{y}=1+2x} \\]

If X = 4:

\\[ \hat{y}=1+(2\times4)=9 \\]

### **💻 Python Implementation from Scratch**

```
import numpy as npX = np.array([1, 2, 3])y = np.array([3, 5, 7])# Step 1: Calculate meansx_mean = np.mean(X)y_mean = np.mean(y)# Step 2: Calculate slope numeratornumerator = np.sum(    (X - x_mean) * (y - y_mean))# Step 3: Calculate slope denominatordenominator = np.sum(    (X - x_mean) ** 2)# Step 4: Calculate slopeslope = numerator / denominator# Step 5: Calculate interceptintercept = y_mean - slope * x_mean# Step 6: Predictprediction = intercept + slope * 4print("Slope:", slope)print("Intercept:", intercept)print("Prediction:", prediction)
```

Output:

```
Slope: 2.0
Intercept: 1.0
Prediction: 9.0
```

### **Scikit-learn Implementation**

```
from sklearn.linear_model import LinearRegressionX = [[1], [2], [3]]y = [3, 5, 7]model = LinearRegression()# Find best coefficients using least squaresmodel.fit(X, y)print(model.coef_)print(model.intercept_)print(model.predict([[4]]))
```

**Important:** మనం manually calculate చేసిన OLS solution ని `LinearRegression().fit()` numerical least-squares methods ద్వారా కనుగొంటుంది.

## **📌 4. Cost Function – Mean Squared Error**

### **What is it?**

**A cost function measures the overall prediction error of a model.**

### **Why do we use it?**

ఏ slope, intercept values better predictions ఇస్తున్నాయో తెలుసుకోవడానికి cost function ఉపయోగిస్తాం.

### **Formula**

\\[ \boxed{MSE=\frac{1}{n}\sum\_{i=1}^{n}(y_i-\hat{y}\_i)^2} \\]

### **Formula Breakdown**

| Operation                | Purpose                |
| ------------------------ | ---------------------- |
| \\(y_i-\hat{y}\_i\\)     | Calculate error        |
| \\((y_i-\hat{y}\_i)^2\\) | Square the error       |
| \\(\sum\\)               | Add all squared errors |
| \\(1/n\\)                | Calculate average      |

### **Why do we square errors?**

Suppose errors are 2 and -2.

Without squaring:

\\[ 2+(-2)=0 \\]

Errors ఉన్నప్పటికీ total zero వచ్చింది.

After squaring:

\\[ 2^2+(-2)^2=4+4=8 \\]

అందువల్ల positive, negative errors cancel అవ్వవు. పెద్ద errors కి ఎక్కువ penalty కూడా వస్తుంది.

### **Manual Calculation**

| Actual | Predicted | Error | Squared Error |
| ------ | --------- | ----- | ------------- |
| 10     | 8         | 2     | 4             |
| 20     | 22        | -2    | 4             |
| 30     | 27        | 3     | 9             |

\\[ MSE=\frac{4+4+9}{3} \\]

\\[ \boxed{MSE=5.67} \\]

### **Python from Scratch**

```
import numpy as npy_actual = np.array([10, 20, 30])y_pred = np.array([8, 22, 27])# Calculate errorerror = y_actual - y_pred# Square the errorsquared_error = error ** 2# Calculate meanmse = np.mean(squared_error)print(mse)
```

### **Scikit-learn**

```
from sklearn.metrics import mean_squared_errormse = mean_squared_error(y_actual, y_pred)print(mse)
```

Output:

```
5.666666666666667
```

## **📌 5. Gradient Descent**

### **What is it?**

**Gradient Descent is an optimization algorithm that repeatedly updates model parameters to minimize the cost function.**

### **Why do we use it?**

Model లో error ఎక్కువగా ఉన్నప్పుడు slope, intercept values ని improve చేయడానికి ఉపయోగిస్తాం.

```
Initial Slope and Intercept
           |
           v
Calculate Predictions
           |
           v
Calculate Cost
           |
           v
Calculate Gradient
           |
           v
Update Slope and Intercept
           |
           v
Repeat Until Minimum Cost
```

### **Mathematical Formula**

\\[ \boxed{ \theta\_{new}=\theta\_{old}- \alpha\frac{\partial J}{\partial\theta} } \\]

| Symbol                          | Meaning                   |
| ------------------------------- | ------------------------- |
| \\(\theta\\)                    | Model parameter           |
| \\(\alpha\\)                    | Learning rate             |
| \\(J\\)                         | Cost function             |
| \\(\partial J/\partial\theta\\) | Gradient — cost మారే rate |

### **Simple Manual Calculation**

Assume:

- Current slope = 2
- Learning rate = 0.1
- Gradient = 4

\\[ \theta\_{new}=2-(0.1\times4) \\]

\\[ \boxed{\theta\_{new}=1.6} \\]

Slope 2 నుండి 1.6 కి update అయింది.

### **Interactive Gradient Descent**

Example cost function: J(w) = (w − 1)²

**Learning rate**

0.10

**Iterations**

5

Updated parameter

# **1.9830**

Current cost

# **0.9664**

The parameter moves toward the minimum with repeated updates.

### **Actual Linear Regression Gradient Formulas**

Cost function:

\\[ J=\frac{1}{2n}\sum(\hat{y}\_i-y_i)^2 \\]

Intercept gradient:

\\[ db=\frac{1}{n}\sum(\hat{y}\_i-y_i) \\]

Slope gradient:

\\[ dw=\frac{1}{n}\sum(\hat{y}\_i-y_i)x_i \\]

Parameter updates:

\\[ b=b-\alpha db \\]

\\[ w=w-\alpha dw \\]

### **Python Implementation**

```
import numpy as npX = np.array([1, 2, 3])y = np.array([3, 5, 7])# Initial parametersw = 0.0b = 0.0learning_rate = 0.1iterations = 1000n = len(X)for i in range(iterations):    # Step 1: Prediction    y_pred = b + w * X    # Step 2: Calculate error    error = y_pred - y    # Step 3: Calculate gradients    dw = np.sum(error * X) / n    db = np.sum(error) / n    # Step 4: Update parameters    w = w - learning_rate * dw    b = b - learning_rate * dbprint("Slope:", round(w, 2))print("Intercept:", round(b, 2))
```

Output:

```
Slope: 2.0
Intercept: 1.0
```

### **Scikit-learn Connection**

```
from sklearn.linear_model import SGDRegressormodel = SGDRegressor(    loss="squared_error",    penalty=None,    learning_rate="constant",    eta0=0.01,    max_iter=10000,    random_state=42)model.fit(X.reshape(-1, 1), y)
```

**Important:** `LinearRegression()` normally uses least-squares solvers, whereas `SGDRegressor()` uses Stochastic Gradient Descent. SGD updates parameters using individual training examples, unlike our batch gradient descent example.

## **📌 6. Regression Evaluation Metrics**

### **Why do we need evaluation metrics?**

Model train చేసిన తర్వాత predictions ఎంత బాగా వస్తున్నాయో తెలుసుకోవడానికి evaluation metrics ఉపయోగిస్తాం.

ఒకే dataset తో అన్ని formulas అర్థం చేసుకుందాం.

| Actual (y) | Predicted (ŷ) | Error | Absolute Error | Squared Error |
| ---------- | ------------- | ----- | -------------- | ------------- |
| 10         | 8             | 2     | 2              | 4             |
| 20         | 22            | -2    | 2              | 4             |
| 30         | 27            | 3     | 3              | 9             |
| **Total**  |               |       | **7**          | **17**        |

### **6.1 MAE — Mean Absolute Error**

**Purpose:** Average గా prediction ఎంత తప్పుగా ఉందో తెలుసుకోవడానికి.

\\[ MAE=\frac{\sum|y_i-\hat{y}\_i|}{n} \\]

\\[ MAE=\frac{2+2+3}{3}=2.33 \\]

```
# From scratchmae = np.mean(np.abs(y_actual - y_pred))
```

```
# Scikit-learnfrom sklearn.metrics import mean_absolute_errormae = mean_absolute_error(y_actual, y_pred)
```

### **6.2 MSE — Mean Squared Error**

**Purpose:** పెద్ద prediction errors కి ఎక్కువ penalty ఇవ్వడానికి.

\\[ MSE=\frac{\sum(y_i-\hat{y}\_i)^2}{n} \\]

\\[ MSE=\frac{4+4+9}{3}=5.67 \\]

```
# From scratchmse = np.mean((y_actual - y_pred) ** 2)
```

```
# Scikit-learnfrom sklearn.metrics import mean_squared_errormse = mean_squared_error(y_actual, y_pred)
```

### **6.3 RMSE — Root Mean Squared Error**

**Purpose:** MSE ని original target unit లోకి తీసుకురావడానికి.

\\[ RMSE=\sqrt{MSE} \\]

\\[ RMSE=\sqrt{5.6667}=2.38 \\]

Suppose target salary is in Lakhs:

| Metric | Unit   |
| ------ | ------ |
| MAE    | Lakhs  |
| MSE    | Lakhs² |
| RMSE   | Lakhs  |

```
# From scratchrmse = np.sqrt(mse)
```

```
# Scikit-learnfrom sklearn.metrics import root_mean_squared_errorrmse = root_mean_squared_error(y_actual, y_pred)
```

### **6.4 R² — Coefficient of Determination**

**Purpose:** Model, mean-based prediction కంటే ఎంత బాగా perform చేస్తుందో తెలుసుకోవడానికి.

\\[ \boxed{R^2=1-\frac{SS\_{res}}{SS\_{tot}}} \\]

Step 1 — Mean:

\\[ \bar{y}=\frac{10+20+30}{3}=20 \\]

Step 2 — Model squared error:

\\[ SS\_{res}=4+4+9=17 \\]

Step 3 — Mean-based squared error:

\\[ SS\_{tot}=(10-20)^2+(20-20)^2+(30-20)^2 \\]

\\[ SS\_{tot}=200 \\]

Step 4 — R²:

\\[ R^2=1-\frac{17}{200} \\]

\\[ \boxed{R^2=0.915} \\]

```
# From scratchss_res = np.sum((y_actual - y_pred) ** 2)ss_tot = np.sum(    (y_actual - np.mean(y_actual)) ** 2)r2 = 1 - (ss_res / ss_tot)
```

```
# Scikit-learnfrom sklearn.metrics import r2_scorer2 = r2_score(y_actual, y_pred)
```

**Important:** R² = 0.915 అంటే classification accuracy 91.5% అని కాదు. Mean baseline తో పోలిస్తే squared error 91.5% తగ్గిందని అర్థం.

మీ reference image లో R² range 0 నుండి 1 వరకు ఇచ్చారు. కానీ R² negative కూడా అవుతుంది.

### **6.5 Adjusted R²**

**Purpose:** Multiple Linear Regression లో unnecessary features add చేయడం వల్ల వచ్చే R² improvement ని account చేయడానికి.

\\[ R^2\_{adj}=1-\frac{(1-R^2)(n-1)}{n-p-1} \\]

| Symbol | Meaning                  |
| ------ | ------------------------ |
| n      | Number of samples        |
| p      | Number of input features |
| R²     | R² score                 |

Example: R² = 0.9, n = 100, p = 5.

\\[ R^2\_{adj}=1-\frac{(1-0.9)(100-1)}{100-5-1} \\]

\\[ R^2\_{adj}\approx0.8947 \\]

```
r2 = 0.9n = 100p = 5adjusted_r2 = 1 - (    (1 - r2) * (n - 1) / (n - p - 1))print(adjusted_r2)
```

ఈ formula ఉపయోగించడానికి `n > p + 1` ఉండాలి.

### **🧪 Interactive Metrics Calculator**

Predicted values మార్చి metrics ఎలా change అవుతున్నాయో చూడండి.

Actual: **10**

Predicted: **8**

Actual: **20**

Predicted: **22**

Actual: **30**

Predicted: **27**

| Actual | Predicted | Error | Error² |
| ------ | --------- | ----- | ------ |
| 10     | 8         | 2     | 4      |
| 20     | 22        | -2    | 4      |
| 30     | 27        | 3     | 9      |

MAE

# **2.333**

MSE

# **5.667**

RMSE

# **2.380**

R²

# **0.915**

Try perfect predictionsReset example

## **📌 7. Multiple Linear Regression Formula**

### **Purpose**

Multiple input features ఆధారంగా ఒక output predict చేయడానికి.

\\[ \boxed{\hat{y}=\beta_0+\beta_1x_1+\beta_2x_2} \\]

Example:

```
Experience ----+
               +--> Model --> Salary
Skill Score ---+
```

Assume learned equation:

\\[ \hat{y}=2+1.5x_1+0.5x_2 \\]

Where experience = 3 and skill score = 4.

\\[ \hat{y}=2+(1.5\times3)+(0.5\times4) \\]

\\[ \boxed{\hat{y}=8.5} \\]

### **Python**

```
intercept = 2experience = 3skill_score = 4b1 = 1.5b2 = 0.5salary = intercept + b1 * experience + b2 * skill_scoreprint(salary)
```

### **Scikit-learn**

```
X = df[["Experience", "Skill_Score"]]y = df["Salary"]model = LinearRegression()model.fit(X, y)print(model.coef_)print(model.intercept_)
```

ఇక్కడ ప్రతి feature కి ఒక coefficient ఉంటుంది.

## **📌 8. Polynomial Regression Formula**

### **Purpose**

Data straight-line relationship కాకుండా curved relationship కలిగి ఉన్నప్పుడు ఉపయోగిస్తాం.

\\[ \boxed{\hat{y}=\beta_0+\beta_1x+\beta_2x^2} \\]

Example:

\\[ \hat{y}=1+2x+3x^2 \\]

When X = 2:

\\[ \hat{y}=1+2(2)+3(2^2) \\]

\\[ \hat{y}=1+4+12=17 \\]

### **Python**

```
x = 2y_pred = 1 + 2 * x + 3 * x ** 2print(y_pred)
```

### **Scikit-learn**

```
from sklearn.preprocessing import PolynomialFeaturesfrom sklearn.linear_model import LinearRegressionX = [[1], [2], [3], [4]]y = [1, 4, 9, 16]# Generate polynomial featurespoly = PolynomialFeatures(    degree=2,    include_bias=False)X_poly = poly.fit_transform(X)# Train modelmodel = LinearRegression()model.fit(X_poly, y)# Predict new valuenew_data = poly.transform([[5]])print(model.predict(new_data))
```

### **How PolynomialFeatures Works**

| Original X | X | X² |
| ---------- | - | -- |
| 1          | 1 | 1  |
| 2          | 2 | 4  |
| 3          | 3 | 9  |
| 4          | 4 | 16 |

`PolynomialFeatures()` కొత్త mathematical features create చేస్తుంది. `LinearRegression()` వాటికి సంబంధించిన coefficients నేర్చుకుంటుంది.

## **🎯 9. How All Formulas Are Connected**

ఇది చాలా ముఖ్యమైన flow. ఏ formula ఎప్పుడు ఉపయోగిస్తామో గుర్తుపెట్టుకోండి.

**Training Dataset**

X and y

**OLS / Gradient Descent**

Find model parameters

**Slope + Intercept**

Learned coefficients

**Regression Equation**

ŷ = b + wx

**Prediction**

model.predict()

**Residual**

Actual − Predicted

**Evaluation Metrics**

MAE · MSE · RMSE · R²

**Model Performance**

Check predictions on unseen data

## **📝 10. Formula and Code Cheat Sheet**

| Formula          | Purpose                       | Python / Scikit-learn               |
| ---------------- | ----------------------------- | ----------------------------------- |
| Mean             | Average value                 | `np.mean()`                         |
| Slope            | Output change                 | `model.coef_`                       |
| Intercept        | Starting value                | `model.intercept_`                  |
| OLS              | Find best coefficients        | `model.fit()` with LinearRegression |
| Prediction       | Predict output                | `model.predict()`                   |
| Residual         | Individual error              | `y_test - y_pred`                   |
| Gradient Descent | Minimize cost                 | `SGDRegressor()`                    |
| MAE              | Average absolute error        | `mean_absolute_error()`             |
| MSE              | Average squared error         | `mean_squared_error()`              |
| RMSE             | Error in original unit        | `root_mean_squared_error()`         |
| R²               | Goodness of fit               | `r2_score()`                        |
| Adjusted R²      | Account for feature count     | Manual formula                      |
| Polynomial       | Generate curved relationships | `PolynomialFeatures()`              |

## **📚 11. Recommended Learning Order**

### **Mathematics preparation**

**0%**

Mean, Sum, Square and Square Root

Linear Regression Equation

Slope and Intercept

Residual (Error)

Ordinary Least Squares (OLS)

Cost Function (MSE)

Derivatives and Gradients

Gradient Descent

MAE, MSE and RMSE

R² and Adjusted R²

Multiple Linear Regression

Polynomial Regression

**నా సూచన:** ఒకేసారి అన్ని formulas memorize చేయవద్దు. ప్రతి formula కి manual calculation చేసి, తర్వాత NumPy తో code రాసి, చివరగా Scikit-learn లో అదే పని ఎలా జరుగుతుందో చూడండి.

ఇకపై మన chapters లో ప్రధానంగా ఈ format follow చేద్దాం:

```
Definition
    |
    v
Why do we use it?
    |
    v
Mathematical Formula
    |
    v
Explain Every Symbol
    |
    v
Step-by-Step Manual Calculation
    |
    v
Python from Scratch
    |
    v
Scikit-learn Implementation
    |
    v
Interview Questions
```

ఈ విధంగా నేర్చుకుంటే **Mathematics + Machine Learning + Python Coding** మూడు ఒకేసారి అర్థమవుతాయి.