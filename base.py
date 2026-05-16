import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# load data set
housing = fetch_california_housing()

# df conversion
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['Target'] = housing.target

df.head()

# explore dataset
print(df.shape)
print(df.info())
print(df.describe())

# check missing values
print(df.isnull().sum())


# preprossesing

X = df.drop('Target', axis=1)
y = df['Target']


# traiin test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

'''
Preprocessing Explanation

Converting to pandas DataFrame makes:

data inspection easier
statistical analysis easier
column handling simpler
Why check missing values?

Missing values can:

break some algorithms
reduce prediction accuracy
introduce bias

California Housing dataset typically has no missing values, but verification is good practice.



Train test split : To evaluate model performance on unseen data.

Without splitting:

model may memorize data
performance evaluation becomes unrealistic
Why feature scaling?

Algorithms like:

SVR
Linear Regression (sometimes)
Gradient methods

perform better when features are on similar scale.

Example:

Population - thousands
Latitude - small values

Without scaling:
larger-value features dominate learning.

'''


models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "Support Vector Regressor": SVR()
}


results = []

for name, model in models.items():

    # SVR requires scaled data
    if name == "Support Vector Regressor":
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    results.append([name, mse, mae, r2])


results_df = pd.DataFrame(
    results,
    columns=["Model", "MSE", "MAE", "R2 Score"]
)

print(results_df)


'''
1. Linear Regression
How it works

Fits a straight-line relationship:

y=mx+c

Predicts target using weighted sum of features.

Why suitable

Good baseline model for continuous target prediction.

Limitation

Cannot capture nonlinear relationships.

2. Decision Tree Regressor
How it works

Splits data into branches using decision rules.

Example:

Median income > threshold?
Housing age < threshold?

Final leaf gives prediction.

Why suitable

Captures nonlinear relationships well.

Limitation

Can overfit.

3. Random Forest Regressor
How it works

Creates multiple decision trees and averages predictions.

Why suitable
handles nonlinear data
reduces overfitting
strong general performance
4. Gradient Boosting Regressor
How it works

Builds trees sequentially.

Each new tree learns errors from previous trees.

Why suitable

Very effective for structured/tabular datasets.

5. Support Vector Regressor (SVR)
How it works

Finds best boundary fitting data within margin tolerance.

Uses support vectors.

Why suitable

Good for complex nonlinear patterns.

Limitation

Slower for large datasets.

'''


# plt.figure(figsize=(10,6))
# sns.barplot(x='Model', y='R2 Score', data=results_df)
# plt.xticks(rotation=45)
# plt.title("Model Comparison by R2 Score")
# plt.show()


best = results_df.loc[results_df['R2 Score'].idxmax()]
worst = results_df.loc[results_df['R2 Score'].idxmin()]

print("Best Model:")
print(best)

print("\nWorst Model:")
print(worst)


'''

Best Model

Random Forest Regressor

Reason:

highest R2
lowest error
captures nonlinear relationships
robust against overfitting
Worst Model

Linear Regression

Reason:

assumes linear relationship
housing prices are nonlinear
underfits complex patterns  '''
