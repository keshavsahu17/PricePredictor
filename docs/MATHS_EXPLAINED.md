# The maths behind the price predictor

This guide explains the mathematical ideas used by the supplied Python project. A feature is an input such as vehicle age. A weight, also called a coefficient, tells the model how much its prediction changes when that input changes. The model learns its weights from historical examples with known selling prices.

The app estimates prices in the historical dataset's context. The fixed reference year of 2020 is a project assumption because the CSV has manufacture years but no observation dates. It is not a claim that every listing was recorded in 2020, and it is not an estimate of current market prices.

## 1 The prediction equation

For one car, the model adds an intercept to a weighted sum of its features:

$$\hat y = \theta_0 + \theta_1 x_1 + \cdots + \theta_p x_p.$$

Here $\hat y$ is the predicted price, $\theta_0$ is the intercept, $x_j$ is feature $j$, and $\theta_j$ is its learned weight. The target is measured in lakh rupees during training. One lakh is 100,000 rupees, so the app multiplies the model's output by 100,000 to display rupees.

**A teaching example, not the trained model:** suppose a simplified formula were price in lakh = 7.0 - 0.4 × age - 0.1 × kilometres in units of 10,000. A five-year-old car driven 50,000 km would have a prediction of 7.0 - 2.0 - 0.5 = 4.5 lakh. The actual fitted coefficients appear in the app and report.

The model is linear in its coefficients. A categorical feature can still be included by representing it with zero-or-one indicator columns.

## 2 Categories and the design matrix

Fuel, seller type, transmission, and owner category are labels. Giving Petrol, Diesel, and CNG arbitrary values 1, 2, and 3 would incorrectly impose equal spacing and a numeric order. Instead, create an indicator for each non-reference category.

For example, with Petrol as the reference, `fuel_Diesel` is 1 for a diesel car and 0 otherwise. A petrol car has zeros in all the fuel indicator columns. Dropping one category per group avoids exact redundancy with the intercept. Owner category is also encoded this way: the data includes 'Test Drive Car', which does not fit a simple ordered ownership count.

Each row of the design matrix represents one car. Its first entry is 1 for the intercept:

$$X = \begin{pmatrix}1 & z_{11} & \cdots & z_{1p} \\ 1 & z_{21} & \cdots & z_{2p} \\ \vdots & \vdots & \ddots & \vdots \\ 1 & z_{n1} & \cdots & z_{np}\end{pmatrix}, \qquad \hat{\mathbf y}=X\boldsymbol\theta.$$

For $n$ training examples and $p$ encoded features, $X$ has shape $n\times(p+1)$, and the coefficient vector has length $p+1$. The implementation adds the intercept exactly once.

## 3 Why feature scaling helps

A kilometre value might be 50,000 while an indicator is only 0 or 1. Very different column scales can make gradient descent take small steps in one direction and overshoot in another. The code standardizes the encoded predictor columns using training statistics:

$$z_j=\frac{x_j-\mu_j}{s_j}.$$

Here $\mu_j$ is the training mean and $s_j$ is the training standard deviation. A zero standard deviation is replaced by 1 to avoid division by zero. The intercept column remains a column of ones.

Split the data first. Fit missing-value handling, category encoding statistics, means, and standard deviations on training rows only. Apply the same saved transformations to the test data and to app inputs. This prevents the test data from influencing the fitted preprocessing. [2]

After fitting on standardized columns, the original-unit coefficient and intercept are:

$$\beta_j=\frac{\theta_j}{s_j}, \qquad \beta_0=\theta_0-\sum_{j=1}^{p}\frac{\theta_j\mu_j}{s_j}.$$

These formulas let the app explain weights in familiar units. An age coefficient is a change in lakh per additional year, while a category coefficient is a difference from the reference category, holding the other included features fixed.

## 4 Error and the training objective

For a row with true price $y_i$ and prediction $\hat y_i$, define the residual as actual minus predicted:

$$r_i=y_i-\hat y_i.$$

A positive residual means the model predicted too little. A negative residual means it predicted too much. Mean squared error is:

$$\operatorname{MSE}=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2.$$

Squaring makes all errors nonnegative and gives large errors more influence. The code optimizes half the MSE for a simpler derivative:

$$J(\boldsymbol\theta)=\frac{1}{2n}\lVert X\boldsymbol\theta-\mathbf y\rVert_2^2.$$

The factor of one half changes neither the best coefficients nor the prediction. It only changes the scale of the objective and its gradient. MSE and this training objective therefore have different numerical values: MSE = 2J.

## 5 The Normal Equation

Differentiate the objective with respect to all coefficients:

$$\nabla J(\boldsymbol\theta)=\frac{1}{n}X^\top(X\boldsymbol\theta-\mathbf y).$$

At a least-squares solution, this gradient is zero. Rearranging gives:

$$X^\top X\boldsymbol\theta=X^\top\mathbf y.$$

If $X^\top X$ is invertible, the familiar textbook formula is:

$$\boldsymbol\theta=(X^\top X)^{-1}X^\top\mathbf y.$$

The project uses the Moore-Penrose pseudoinverse so exact redundancy does not simply crash the solver:

$$\boldsymbol\theta=(X^\top X)^+X^\top\mathbf y.$$

NumPy provides the underlying matrix pseudoinverse operation. The regression equation and fitting logic are written explicitly; no library regression estimator fits either scratch model. NumPy documents that its pseudoinverse uses singular-value decomposition. [3]

Forming $X^\top X$ can amplify numerical conditioning problems. Scaling helps this small teaching example. In larger or poorly conditioned applications, directly solving the least-squares problem using an SVD or QR factorization is usually preferable. This project retains the explicit Normal Equation to match the assignment and checks agreement with a library least-squares implementation.

## 6 Gradient descent

Gradient descent starts with a coefficient vector, computes which direction increases error, and moves in the opposite direction:

$$\boldsymbol\theta_{t+1}=\boldsymbol\theta_t-\alpha\frac{1}{n}X^\top(X\boldsymbol\theta_t-\mathbf y).$$

The learning rate $\alpha$ controls step size. An excessively large value can make the loss increase or diverge. A very small value takes many iterations. The supplied training run records the actual learning rate, iteration count, convergence flag, and loss history in its results files.

This is **batch** gradient descent: every update uses all training rows. All coefficients update together using the same previous coefficient vector. The intercept updates through the column of ones. The objective is convex, so a suitably chosen learning rate can approach a global least-squares solution. With redundant columns, more than one coefficient vector can give the same predictions.

The learning rate is determined using training data. The held-out test set is used to evaluate the trained models, not to choose the learning rate or stop the optimizer.

## 7 The probabilistic interpretation

The Gaussian regression model assumes that the observed price equals a linear mean plus random error:

$$y_i=\mathbf x_i^\top\boldsymbol\theta+\varepsilon_i, \qquad \varepsilon_i\overset{\mathrm{iid}}{\sim}\mathcal N(0,\sigma^2).$$

Equivalently, the conditional price distribution is Normal with mean $\mathbf x_i^\top\boldsymbol\theta$ and constant variance $\sigma^2$. Independence lets us multiply the individual observation densities to obtain a likelihood. Its negative log is:

$$-\log L=\frac{n}{2}\log(2\pi\sigma^2)+\frac{1}{2\sigma^2}\sum_{i=1}^{n}(y_i-\mathbf x_i^\top\boldsymbol\theta)^2.$$

For fixed positive variance, only the sum of squared residuals depends on the coefficients. Maximizing the Gaussian likelihood therefore gives the same coefficients as minimizing squared error. This explains the statistical interpretation of least squares.

The derivation is an assumption-based model. Real vehicle-price residuals can be skewed or have changing variance. A failed normality check does not prevent the least-squares calculations from running, but it undermines simple Gaussian inference and interval claims. The app does not advertise a confidence or prediction interval.

## 8 Evaluation metrics

Use unseen test rows to report how well the fitted model generalizes within this dataset:

$$\operatorname{RMSE}=\sqrt{\operatorname{MSE}}, \qquad \operatorname{MAE}=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|.$$

RMSE and MAE have the same units as price. MSE has squared price units. If the RMSE is expressed in lakh, multiply it by 100,000 to express it in rupees. For MSE, multiply by $100{,}000^2$ instead.

$$R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y_{\mathrm{test}})^2}.$$

An $R^2$ of 1 means perfect predictions on that evaluation set. An $R^2$ of 0 matches the squared-error performance of predicting that set's own mean. Negative values are possible. **R² is not a percentage of cars priced correctly.**

The project also reports a deployable baseline that predicts the training-set mean for every test car. Its test R² can be slightly negative because the training mean and test mean need not be equal. A constant target makes the usual R² denominator zero; the implementation handles this explicitly rather than hiding a divide-by-zero result.

## 9 Reading residual plots

The actual-versus-predicted plot should lie near the diagonal for a strong model. The residual-versus-predicted plot helps reveal curvature, systematic bias, and a widening spread. A residual histogram shows the error distribution's shape. A Normal Q-Q plot compares sorted residuals with theoretical Normal quantiles: substantial deviations from a straight line suggest that Normality is implausible. [5]

The report also gives a Shapiro-Wilk result. Its null hypothesis is Normality. A small p-value is evidence against that hypothesis under the test's assumptions. A large p-value is not proof of Normality. Treat residual tests as diagnostics alongside plots because fitted residuals and omitted structure complicate the ideal test assumptions. [6]

Do not remove difficult test rows merely to make a plot look Normal or improve a reported score. Any proposed transformation or richer model should be chosen through training-only validation and evaluated using a fresh untouched test set.

## 10 Explaining a prediction responsibly

The app adds an original-unit intercept to each feature's contribution. The full-precision contributions sum to the raw prediction, with small display-rounding differences possible. A categorical contribution is interpreted relative to its reference category. A zero contribution means 'reference level' or a zero numerical value; it does not mean the feature is irrelevant.

Holding the other included predictors constant is a mathematical comparison inside the fitted model. It is not evidence that changing one car's fuel type would cause its sale price to change by that amount. Brand, model, trim, condition, location, listing date, and accident history can affect prices and are not captured by these six inputs.

The intercept describes the model's baseline combination with numeric features set to zero. That combination can be unrealistic, so the intercept is needed for the equation but is not necessarily a sensible standalone car price. The code preserves raw predictions. If a prediction is negative, the app flags that the linear model is outside a useful pricing region instead of silently replacing the value with zero.

## References

[1] Nehal Birla and collaborators. Vehicle dataset, Kaggle. https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

[2] scikit-learn. Common pitfalls and recommended practices, data leakage. https://scikit-learn.org/stable/common_pitfalls.html

[3] NumPy. numpy.linalg.pinv. https://numpy.org/doc/stable/reference/generated/numpy.linalg.pinv.html

[4] scikit-learn. LinearRegression. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html

[5] NIST/SEMATECH. How can I test whether or not the random errors are distributed normally. https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd445.htm

[6] SciPy. scipy.stats.shapiro. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.shapiro.html

Source documentation checked on 30 November 2026. The supplied environment versions are recorded separately from the live documentation versions.
