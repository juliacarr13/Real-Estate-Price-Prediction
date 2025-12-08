# Final Project
Julia Carr

The Data

I chose to use a real estate and housing price prediction dataset. This
dataset identifies 12 different home features that contribute to the
value of a home. This dataset includes analysis on 545 homes. I will be
going into real estate finance following graduation, so this dataset was
immediately interesting to me. However, I wanted to approach this
dataset and my problem from the perspectives of home developers. The
housing market is extremely competitive so I believe this dataset and my
subsequent models would be helpful for developers to understand how
different home features contribute to home prices. They can then use the
models to make the greatest return on their development investment.

``` python
import pandas as pd

housing = pd.read_csv('~/Downloads/Housing.csv')

housing
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | price | area | bedrooms | bathrooms | stories | mainroad | guestroom | basement | hotwaterheating | airconditioning | parking | prefarea | furnishingstatus |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | 13300000 | 7420 | 4 | 2 | 3 | yes | no | no | no | yes | 2 | yes | furnished |
| 1 | 12250000 | 8960 | 4 | 4 | 4 | yes | no | no | no | yes | 3 | no | furnished |
| 2 | 12250000 | 9960 | 3 | 2 | 2 | yes | no | yes | no | no | 2 | yes | semi-furnished |
| 3 | 12215000 | 7500 | 4 | 2 | 2 | yes | no | yes | no | yes | 3 | yes | furnished |
| 4 | 11410000 | 7420 | 4 | 1 | 2 | yes | yes | yes | no | yes | 2 | no | furnished |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |
| 540 | 1820000 | 3000 | 2 | 1 | 1 | yes | no | yes | no | no | 2 | no | unfurnished |
| 541 | 1767150 | 2400 | 3 | 1 | 1 | no | no | no | no | no | 0 | no | semi-furnished |
| 542 | 1750000 | 3620 | 2 | 1 | 1 | yes | no | no | no | no | 0 | no | unfurnished |
| 543 | 1750000 | 2910 | 3 | 1 | 1 | no | no | no | no | no | 0 | no | furnished |
| 544 | 1750000 | 3850 | 3 | 1 | 2 | yes | no | no | no | no | 0 | no | unfurnished |

<p>545 rows × 13 columns</p>
</div>

Configuring the Data:

I am grouping the predictors that return yes/no in terms of present home
features. After grouping these features, I am running a lambda function
to convert the yes/no to 1/0 for easier modeling and interpretation.

``` python
import statsmodels.api as sm

import numpy as np

cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']

for c in cols:
    housing[c] = housing[c].apply(lambda x: 1 if x == 'yes' else 0)

housing
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | price | area | bedrooms | bathrooms | stories | mainroad | guestroom | basement | hotwaterheating | airconditioning | parking | prefarea | furnishingstatus |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | 13300000 | 7420 | 4 | 2 | 3 | 1 | 0 | 0 | 0 | 1 | 2 | 1 | furnished |
| 1 | 12250000 | 8960 | 4 | 4 | 4 | 1 | 0 | 0 | 0 | 1 | 3 | 0 | furnished |
| 2 | 12250000 | 9960 | 3 | 2 | 2 | 1 | 0 | 1 | 0 | 0 | 2 | 1 | semi-furnished |
| 3 | 12215000 | 7500 | 4 | 2 | 2 | 1 | 0 | 1 | 0 | 1 | 3 | 1 | furnished |
| 4 | 11410000 | 7420 | 4 | 1 | 2 | 1 | 1 | 1 | 0 | 1 | 2 | 0 | furnished |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |
| 540 | 1820000 | 3000 | 2 | 1 | 1 | 1 | 0 | 1 | 0 | 0 | 2 | 0 | unfurnished |
| 541 | 1767150 | 2400 | 3 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | semi-furnished |
| 542 | 1750000 | 3620 | 2 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | unfurnished |
| 543 | 1750000 | 2910 | 3 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | furnished |
| 544 | 1750000 | 3850 | 3 | 1 | 2 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | unfurnished |

<p>545 rows × 13 columns</p>
</div>

Question: What are the key predictors of housing price, enabling
developers to focus on features that offer the highest return on
investment? Goal: Identify which home features provide the highest value
uplift in predicting home price.

Distribution Visualizations

I have created several boxplots with categorical variables against home
price to demonstrate the distribution of these different variables and
how the increase of these features changes the spread of home price. I
chose to use a boxplot as my visualization because of the categorical
nature of these variables and believed it would be most clear to compare
the different categories within each variable.

Additionally, I created a scatterplot demonstrating the relationship
between area and price. I chose to use a scatterplot because area and
price are continuous numeric variables and each home can be represented
by a single dot. This was a helpful visualization to analyze the overall
trend of the data and begin to understand the correlation of the
variables.

``` python
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))
sns.histplot(housing['price'], color='royalblue')
plt.title("Distribution of House Prices")
plt.show()
```

![](readme_files/figure-commonmark/cell-4-output-1.png)

``` python
plt.figure(figsize=(10, 6))
sns.boxplot(data=housing, x='bedrooms', y='price')
plt.xlabel('Bedrooms')
plt.ylabel('Price')
plt.title('Price Distribution Across Number of Bedrooms')
plt.show()

plt.figure(figsize=(10,6))
sns.boxplot(data=housing, x='bathrooms', y='price')
plt.show()

plt.figure(figsize=(10,6))
sns.boxplot(data=housing, x='stories', y='price')
plt.show()

plt.figure(figsize=(10,6))
sns.boxplot(data=housing, x='parking', y='price')
plt.show()

plt.figure(figsize=(10, 6))
sns.boxplot(data=housing, x='furnishingstatus', y='price')
plt.title('Price Distribution Across Furnishing Status')
plt.xlabel('Furnishing Status')
plt.ylabel('Price')
plt.show()
```

![](readme_files/figure-commonmark/cell-5-output-1.png)

![](readme_files/figure-commonmark/cell-5-output-2.png)

![](readme_files/figure-commonmark/cell-5-output-3.png)

![](readme_files/figure-commonmark/cell-5-output-4.png)

![](readme_files/figure-commonmark/cell-5-output-5.png)

``` python
plt.figure(figsize=(10, 6))
sns.scatterplot(data=housing, x = 'area', y='price')
plt.title('Relationship Between Home Size and Price')
plt.xlabel('Area')
plt.ylabel('Price')
plt.show()
```

![](readme_files/figure-commonmark/cell-6-output-1.png)

Linear Regression Model

I began by running a linear regression model to better understand how
each feature changes home price holding all else constant. Furthermore,
I will be able to interpret the coefficients to better answer my
question and fulfill my goal.

``` python
import statsmodels.api as sm

X = housing.drop(columns = ['price', 'furnishingstatus'])
y = housing['price']

X = sm.add_constant(X)

model1 = sm.OLS(y, X).fit()

print(model1.summary())
```

                                OLS Regression Results                            
    ==============================================================================
    Dep. Variable:                  price   R-squared:                       0.673
    Model:                            OLS   Adj. R-squared:                  0.666
    Method:                 Least Squares   F-statistic:                     99.81
    Date:                Mon, 08 Dec 2025   Prob (F-statistic):          1.01e-121
    Time:                        11:56:46   Log-Likelihood:                -8338.8
    No. Observations:                 545   AIC:                         1.670e+04
    Df Residuals:                     533   BIC:                         1.675e+04
    Df Model:                          11                                         
    Covariance Type:            nonrobust                                         
    ===================================================================================
                          coef    std err          t      P>|t|      [0.025      0.975]
    -----------------------------------------------------------------------------------
    const           -2.831e+05   2.39e+05     -1.185      0.236   -7.52e+05    1.86e+05
    area              248.1692     24.535     10.115      0.000     199.971     296.367
    bedrooms         1.285e+05   7.33e+04      1.752      0.080   -1.56e+04    2.73e+05
    bathrooms        1.006e+06   1.04e+05      9.633      0.000    8.01e+05    1.21e+06
    stories          4.571e+05   6.49e+04      7.046      0.000     3.3e+05    5.85e+05
    mainroad         4.665e+05   1.43e+05      3.256      0.001    1.85e+05    7.48e+05
    guestroom        3.173e+05   1.33e+05      2.384      0.017    5.58e+04    5.79e+05
    basement          3.82e+05   1.11e+05      3.434      0.001    1.63e+05       6e+05
    hotwaterheating  8.979e+05   2.25e+05      3.984      0.000    4.55e+05    1.34e+06
    airconditioning  8.803e+05   1.09e+05      8.068      0.000    6.66e+05    1.09e+06
    parking          2.985e+05   5.89e+04      5.067      0.000    1.83e+05    4.14e+05
    prefarea         6.577e+05   1.17e+05      5.624      0.000    4.28e+05    8.87e+05
    ==============================================================================
    Omnibus:                       93.420   Durbin-Watson:                   1.189
    Prob(Omnibus):                  0.000   Jarque-Bera (JB):              247.123
    Skew:                           0.854   Prob(JB):                     2.18e-54
    Kurtosis:                       5.822   Cond. No.                     3.07e+04
    ==============================================================================

    Notes:
    [1] Standard Errors assume that the covariance matrix of the errors is correctly specified.
    [2] The condition number is large, 3.07e+04. This might indicate that there are
    strong multicollinearity or other numerical problems.

``` python
model2 = sm.formula.ols('price~C(furnishingstatus)', housing).fit().summary()

model2
```

|                   |                  |                     |           |
|-------------------|------------------|---------------------|-----------|
| Dep. Variable:    | price            | R-squared:          | 0.094     |
| Model:            | OLS              | Adj. R-squared:     | 0.091     |
| Method:           | Least Squares    | F-statistic:        | 28.27     |
| Date:             | Mon, 08 Dec 2025 | Prob (F-statistic): | 2.09e-12  |
| Time:             | 11:56:46         | Log-Likelihood:     | -8616.5   |
| No. Observations: | 545              | AIC:                | 1.724e+04 |
| Df Residuals:     | 542              | BIC:                | 1.725e+04 |
| Df Model:         | 2                |                     |           |
| Covariance Type:  | nonrobust        |                     |           |

OLS Regression Results

|  |  |  |  |  |  |  |
|----|----|----|----|----|----|----|
|  | coef | std err | t | P\>\|t\| | \[0.025 | 0.975\] |
| Intercept | 5.496e+06 | 1.51e+05 | 36.466 | 0.000 | 5.2e+06 | 5.79e+06 |
| C(furnishingstatus)\[T.semi-furnished\] | -5.882e+05 | 1.92e+05 | -3.069 | 0.002 | -9.65e+05 | -2.12e+05 |
| C(furnishingstatus)\[T.unfurnished\] | -1.482e+06 | 2.01e+05 | -7.357 | 0.000 | -1.88e+06 | -1.09e+06 |

|                |         |                   |          |
|----------------|---------|-------------------|----------|
| Omnibus:       | 124.100 | Durbin-Watson:    | 0.174    |
| Prob(Omnibus): | 0.000   | Jarque-Bera (JB): | 241.918  |
| Skew:          | 1.272   | Prob(JB):         | 2.94e-53 |
| Kurtosis:      | 5.046   | Cond. No.         | 4.22     |

<br/><br/>Notes:<br/>[1] Standard Errors assume that the covariance matrix of the errors is correctly specified.

Linear Regression Interpretation: The linear regression model returns an
r-squared value of 67.5% meaning that the model explains 67.3% of the
variation. Most of the variables have a p-value \< 0.005 except for
bedrooms and guestroom meaning that those variables are not
statistically significant in this model. However, after analyzing the
resulting coefficients, I identified that many of the coefficients were
unusually high numbers. Furthermore, the model had a note that the large
coefficient numbers may indicate strong multicollinearity, which
confirmed my initial skepticism.

Corr Plot

To find the variables with the strongest multicollinearity, I made a
heatmap that gave the correlation between all of the variables. Any
boxes showing white or red coloring indicate highest multicollinearity.
From this plot, I can determine what variables to remove from the model
in attempts to further clean the model in attempt to come to the best
interpretation and conclusion.

``` python
corr = housing.corr(numeric_only=True)

# Sort from strongest to weakest correlation
# Plot
plt.figure(figsize=(6, 10))
sns.heatmap(
    corr,
    annot=True,
    cmap="vlag",
    fmt=".2f"
)

plt.title("Correlation of Home Features with Price", fontsize=14)
plt.ylabel("Home Features")
plt.xlabel("Correlation with Price")
plt.show()
```

![](readme_files/figure-commonmark/cell-9-output-1.png)

Linear Regression with selected variables

I began by removing the bedrooms variable as it has high correlation
with both bathrooms and stories. As a result, I got an adusted r-squared
value of 66.5% which was just about the same as the original model.

``` python
import statsmodels.api as sm

features = ['area', 'bathrooms', 
'stories', 'mainroad', 'guestroom', 'basement', 
'hotwaterheating', 'airconditioning', 'parking', 'prefarea']
X = housing[features]
y = housing['price']

X = sm.add_constant(X)
model3 = sm.OLS(y, X).fit()
print(model3.summary())
```

                                OLS Regression Results                            
    ==============================================================================
    Dep. Variable:                  price   R-squared:                       0.671
    Model:                            OLS   Adj. R-squared:                  0.665
    Method:                 Least Squares   F-statistic:                     109.1
    Date:                Mon, 08 Dec 2025   Prob (F-statistic):          4.30e-122
    Time:                        11:56:46   Log-Likelihood:                -8340.3
    No. Observations:                 545   AIC:                         1.670e+04
    Df Residuals:                     534   BIC:                         1.675e+04
    Df Model:                          10                                         
    Covariance Type:            nonrobust                                         
    ===================================================================================
                          coef    std err          t      P>|t|      [0.025      0.975]
    -----------------------------------------------------------------------------------
    const           -3.476e+04   1.93e+05     -0.180      0.857   -4.13e+05    3.44e+05
    area              251.6466     24.502     10.270      0.000     203.514     299.779
    bathrooms        1.047e+06   1.02e+05     10.272      0.000    8.47e+05    1.25e+06
    stories          4.973e+05   6.08e+04      8.177      0.000    3.78e+05    6.17e+05
    mainroad         4.365e+05   1.43e+05      3.063      0.002    1.57e+05    7.16e+05
    guestroom        3.123e+05   1.33e+05      2.342      0.020    5.04e+04    5.74e+05
    basement         4.096e+05    1.1e+05      3.713      0.000    1.93e+05    6.26e+05
    hotwaterheating  9.061e+05   2.26e+05      4.014      0.000    4.63e+05    1.35e+06
    airconditioning  8.785e+05   1.09e+05      8.036      0.000    6.64e+05    1.09e+06
    parking          3.062e+05   5.89e+04      5.203      0.000    1.91e+05    4.22e+05
    prefarea         6.621e+05   1.17e+05      5.652      0.000    4.32e+05    8.92e+05
    ==============================================================================
    Omnibus:                       98.532   Durbin-Watson:                   1.188
    Prob(Omnibus):                  0.000   Jarque-Bera (JB):              268.830
    Skew:                           0.889   Prob(JB):                     4.21e-59
    Kurtosis:                       5.946   Cond. No.                     2.73e+04
    ==============================================================================

    Notes:
    [1] Standard Errors assume that the covariance matrix of the errors is correctly specified.
    [2] The condition number is large, 2.73e+04. This might indicate that there are
    strong multicollinearity or other numerical problems.

Next, I removed guestroom because of its high correlation with basement
and believed it would have similar affect as bedroom. This model
resulted in an adjusted r-squared value of 66.2%, again very similar to
the original model. However, I was still getting high coefficient
numbers indicating that multicollinearity was still present.

``` python
import statsmodels.api as sm

features = ['area', 'bathrooms', 
'stories', 'mainroad', 'basement', 
'hotwaterheating', 'airconditioning', 'parking', 'prefarea']
X = housing[features]
y = housing['price']

X = sm.add_constant(X)
model4 = sm.OLS(y, X).fit()
print(model4.summary())
```

                                OLS Regression Results                            
    ==============================================================================
    Dep. Variable:                  price   R-squared:                       0.668
    Model:                            OLS   Adj. R-squared:                  0.662
    Method:                 Least Squares   F-statistic:                     119.6
    Date:                Mon, 08 Dec 2025   Prob (F-statistic):          5.74e-122
    Time:                        11:56:46   Log-Likelihood:                -8343.1
    No. Observations:                 545   AIC:                         1.671e+04
    Df Residuals:                     535   BIC:                         1.675e+04
    Df Model:                           9                                         
    Covariance Type:            nonrobust                                         
    ===================================================================================
                          coef    std err          t      P>|t|      [0.025      0.975]
    -----------------------------------------------------------------------------------
    const           -7.876e+04   1.92e+05     -0.409      0.683   -4.57e+05    2.99e+05
    area              256.5984     24.513     10.468      0.000     208.444     304.752
    bathrooms        1.057e+06   1.02e+05     10.340      0.000    8.57e+05    1.26e+06
    stories          5.053e+05    6.1e+04      8.287      0.000    3.86e+05    6.25e+05
    mainroad         4.485e+05   1.43e+05      3.136      0.002    1.68e+05    7.29e+05
    basement         5.001e+05   1.04e+05      4.820      0.000    2.96e+05    7.04e+05
    hotwaterheating  9.065e+05   2.27e+05      3.999      0.000    4.61e+05    1.35e+06
    airconditioning  8.977e+05   1.09e+05      8.201      0.000    6.83e+05    1.11e+06
    parking          2.999e+05    5.9e+04      5.078      0.000    1.84e+05    4.16e+05
    prefarea         6.735e+05   1.18e+05      5.730      0.000    4.43e+05    9.04e+05
    ==============================================================================
    Omnibus:                       94.725   Durbin-Watson:                   1.199
    Prob(Omnibus):                  0.000   Jarque-Bera (JB):              247.460
    Skew:                           0.870   Prob(JB):                     1.84e-54
    Kurtosis:                       5.805   Cond. No.                     2.73e+04
    ==============================================================================

    Notes:
    [1] Standard Errors assume that the covariance matrix of the errors is correctly specified.
    [2] The condition number is large, 2.73e+04. This might indicate that there are
    strong multicollinearity or other numerical problems.

In this model, I removed area from the features. In this model, I was no
longer getting the note about multicollinearity but still had very high
coefficients.

``` python
import statsmodels.api as sm

features = ['bathrooms', 
'stories', 'mainroad', 'basement', 
'hotwaterheating', 'airconditioning', 'parking', 'prefarea']
X = housing[features]
y = housing['price']

X = sm.add_constant(X)
model5 = sm.OLS(y, X).fit()
print(model5.summary())
```

                                OLS Regression Results                            
    ==============================================================================
    Dep. Variable:                  price   R-squared:                       0.600
    Model:                            OLS   Adj. R-squared:                  0.594
    Method:                 Least Squares   F-statistic:                     100.5
    Date:                Mon, 08 Dec 2025   Prob (F-statistic):          1.69e-101
    Time:                        11:56:46   Log-Likelihood:                -8393.9
    No. Observations:                 545   AIC:                         1.681e+04
    Df Residuals:                     536   BIC:                         1.684e+04
    Df Model:                           8                                         
    Covariance Type:            nonrobust                                         
    ===================================================================================
                          coef    std err          t      P>|t|      [0.025      0.975]
    -----------------------------------------------------------------------------------
    const            6.554e+05   1.97e+05      3.335      0.001    2.69e+05    1.04e+06
    bathrooms        1.194e+06   1.11e+05     10.730      0.000    9.75e+05    1.41e+06
    stories          4.773e+05   6.68e+04      7.145      0.000    3.46e+05    6.08e+05
    mainroad         7.543e+05   1.54e+05      4.913      0.000    4.53e+05    1.06e+06
    basement         4.568e+05   1.14e+05      4.018      0.000    2.33e+05     6.8e+05
    hotwaterheating  8.928e+05   2.49e+05      3.591      0.000    4.04e+05    1.38e+06
    airconditioning  1.057e+06   1.19e+05      8.891      0.000    8.23e+05    1.29e+06
    parking          4.682e+05   6.23e+04      7.516      0.000    3.46e+05    5.91e+05
    prefarea         8.826e+05   1.27e+05      6.949      0.000    6.33e+05    1.13e+06
    ==============================================================================
    Omnibus:                       87.659   Durbin-Watson:                   1.120
    Prob(Omnibus):                  0.000   Jarque-Bera (JB):              221.867
    Skew:                           0.819   Prob(JB):                     6.64e-49
    Kurtosis:                       5.663   Cond. No.                         13.9
    ==============================================================================

    Notes:
    [1] Standard Errors assume that the covariance matrix of the errors is correctly specified.

Finally, I removed bathrooms and hot water heating and was able to get
the coefficient numbers to a reasonable level without the adjusted
r-squared to drop too much. This was my best fitting model and while the
note signalling multicollinearity, the coefficients made the most sense.

``` python
import statsmodels.api as sm

features = ['area', 'bedrooms', 
'stories', 'mainroad', 'guestroom', 'basement', 'airconditioning', 'parking', 'prefarea']
X = housing[features]
y = housing['price']

X = sm.add_constant(X)
model4 = sm.OLS(y, X).fit()
print(model4.summary())
```

                                OLS Regression Results                            
    ==============================================================================
    Dep. Variable:                  price   R-squared:                       0.604
    Model:                            OLS   Adj. R-squared:                  0.597
    Method:                 Least Squares   F-statistic:                     90.53
    Date:                Mon, 08 Dec 2025   Prob (F-statistic):          1.48e-101
    Time:                        11:56:46   Log-Likelihood:                -8391.4
    No. Observations:                 545   AIC:                         1.680e+04
    Df Residuals:                     535   BIC:                         1.685e+04
    Df Model:                           9                                         
    Covariance Type:            nonrobust                                         
    ===================================================================================
                          coef    std err          t      P>|t|      [0.025      0.975]
    -----------------------------------------------------------------------------------
    const            1.346e+05   2.58e+05      0.521      0.602   -3.73e+05    6.42e+05
    area              271.8759     26.832     10.132      0.000     219.167     324.585
    bedrooms         2.991e+05   7.85e+04      3.810      0.000    1.45e+05    4.53e+05
    stories          6.004e+05   6.97e+04      8.616      0.000    4.64e+05    7.37e+05
    mainroad         4.047e+05   1.57e+05      2.572      0.010    9.56e+04    7.14e+05
    guestroom        3.796e+05   1.46e+05      2.597      0.010    9.25e+04    6.67e+05
    basement         4.943e+05   1.22e+05      4.062      0.000    2.55e+05    7.33e+05
    airconditioning  8.602e+05   1.18e+05      7.262      0.000    6.27e+05    1.09e+06
    parking          3.745e+05   6.42e+04      5.830      0.000    2.48e+05    5.01e+05
    prefarea         6.028e+05   1.28e+05      4.698      0.000    3.51e+05    8.55e+05
    ==============================================================================
    Omnibus:                       91.095   Durbin-Watson:                   1.081
    Prob(Omnibus):                  0.000   Jarque-Bera (JB):              226.364
    Skew:                           0.855   Prob(JB):                     7.01e-50
    Kurtosis:                       5.654   Cond. No.                     3.03e+04
    ==============================================================================

    Notes:
    [1] Standard Errors assume that the covariance matrix of the errors is correctly specified.
    [2] The condition number is large, 3.03e+04. This might indicate that there are
    strong multicollinearity or other numerical problems.

The analysis shows that the features offering the strongest return on
investment are area, number of stories, air conditioning, parking,
basement, preferred location, and bedrooms, as these consistently
demonstrate the largest and most statistically significant effects on
housing price. By prioritizing these high-impact attributes, developers
can make more strategic investment decisions and allocate resources
toward the upgrades that most effectively increase home value and
overall profitability.
