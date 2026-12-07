---
title: Used Car Price Prediction Using Linear Regression
subtitle: Project 9 academic project report
date: 30 November 2026
---

# Project purpose and findings

This project implements a used-car price estimator using two forms of ordinary least squares written from scratch: the Normal Equation and batch gradient descent. A local Python web app accepts vehicle details, displays a historical price estimate, and explains the contribution of each feature. The project covers Unit IV regression and the Normal Equation, the probabilistic interpretation of regression, and Unit III mean squared error and gradient descent.

The two scratch implementations agree with the scikit-learn benchmark to numerical precision on the supplied split. The simple six-input model achieves test R² of **0.3608**, RMSE of **4.3266 lakh INR**, and MAE of **2.0941 lakh INR**. These results demonstrate correct optimization and a useful comparison with a mean-price baseline, while showing substantial prediction error. The residuals depart strongly from a Normal distribution, and 41 of 716 held-out predictions are negative. The model is therefore an educational baseline with clear limits for practical valuation.

**Historical scope.** The CSV does not provide listing observation dates. We use 2020 as a fixed reference year, based on the latest manufacture year in this file, solely to define age consistently. This does not establish the date of every listing. The app does not claim to quote prices for 2026 or any current market.

## Deliverables and requirement coverage

| Assignment requirement | Implemented evidence |
|:---|:---|
| Clean data, scale features, construct the design matrix | `price_model/preprocessing.py`, cleaning audit and saved preprocessing state |
| Train the Normal Equation and gradient descent | `price_model/linear.py`, saved weights and optimizer history |
| Report weights, MSE and R² | `results/metrics.json`, `coefficients.csv`, model report tab |
| Check residuals and approximate Normality | Four evaluation figures, Shapiro-Wilk diagnostic and interpretation |
| Compare with scikit-learn | Identical design matrices and split with `LinearRegression(fit_intercept=False)` |
| Provide a prediction form and coefficient explanations | `app.py`, `static/`, additive price breakdown and reference categories |
| Explain accuracy and limits | This report and the app's model report |

This report corresponds to the supplied files and the random seed 42 run. The assignment covers roll numbers 54 to 59.

# Dataset and preparation

## Source and target

The project uses Nehal Birla and collaborators' Vehicle dataset on Kaggle, specifically `CAR DETAILS FROM CAR DEKHO.csv`. The original CSV is bundled as `data/cardekho.csv` so training and the app work without a later download. Kaggle describes the data as used-car information intended for tasks including price prediction. [1]

The eight source columns are name, year, selling_price, km_driven, fuel, seller_type, transmission, and owner. The target is the recorded `selling_price`, in INR. For numerical readability, training divides it by 100,000 and works in lakh INR. The raw file has manufacture years 1992 through 2020 and recorded prices from INR 20,000 to INR 8,900,000. These values describe the file; they do not establish representativeness of the current vehicle market.

The six app inputs are manufacture year, kilometres driven, fuel, seller type, transmission, and owner category. The `name` field helps preserve source identity for cleaning but is not a predictor. Brand and model information contained in that field are deliberately outside this simple baseline.

## Cleaning audit

| Stage | Number of rows |
|:---|---:|
| Raw CSV | 4,340 |
| Exact duplicate rows removed | 763 |
| Invalid rows removed | 0 |
| Unsupported Electric rows removed | 1 |
| Clean rows available | 3,576 |
| Training set | 2,860 |
| Held-out test set | 716 |

Cleaning removes exact source duplicates before splitting, checks that the target is finite and positive, validates numerical inputs, and excludes unsupported categories. The only Electric observation is outside the declared scope because one example cannot support an informative category estimate and evaluation. The raw file remains unchanged. No target outlier filter is applied: expensive vehicles remain part of the evaluation.

There are no missing predictor cells in this supplied run. The implementation still supports missing values during training: numeric medians and categorical modes are learned from training rows, then reused when transforming data. The interactive form requires complete valid inputs instead of silently imputing an incomplete user submission.

## Split and leakage prevention

The code uses a NumPy random generator with seed 42 to permute cleaned rows. It assigns the first ceiling of 20 percent to the test set and the remainder to training. Source row identifiers are saved in `results/split_indices.json`, so the exact division can be inspected. No source row occurs in both sets.

Preprocessing learns its medians, modes, means and standard deviations from the training set only. The fixed category vocabulary and reference categories are part of the model specification. Test data uses the same saved transformation. This follows the standard rule that held-out data must not influence fitted preprocessing. [2]

Only exact observable duplicates can be removed. The file contains no persistent vehicle identifiers, so unrecognized repeated listings may remain. A random split estimates performance for similar historical records, not a future-year or different-region deployment.

## Design matrix

Age is defined as 2020 minus manufacture year. Distance is expressed in units of 10,000 km. Categories use one indicator for each non-reference level. Reference levels are Petrol, Individual seller, Manual transmission, and First Owner. The owner categories include Test Drive Car, so treating owner status as a single ordered number would be inappropriate.

There are 12 encoded predictor columns and one intercept column, giving a training design matrix of shape **2,860 by 13**. All encoded predictors are standardized with population standard deviations learned on training rows. A constant feature uses scale 1. The intercept remains unscaled. The supplied training matrix has rank 13 and condition number approximately 2.275.

# Model and training methods

## Linear prediction and objective

For design matrix $X$, coefficient vector $\theta$, and target vector $\mathbf y$:

$$\hat{\mathbf y}=X\theta, \qquad J(\theta)=\frac{1}{2n}\lVert X\theta-\mathbf y\rVert_2^2.$$

The training objective is half of MSE. This convention simplifies its derivative without changing the optimum. The two fitting functions, data split, preprocessing and metric formulas are implemented in this project. NumPy supplies array operations and linear algebra primitives. Pandas reads and structures data. SciPy supplies statistical diagnostics, while scikit-learn is used only as a comparison estimator.

## Normal Equation

Setting the objective gradient to zero gives $X^\top X\theta=X^\top\mathbf y$. The textbook inverse formula applies when the Gram matrix is invertible. The implementation uses the pseudoinverse:

$$\theta=(X^\top X)^+X^\top\mathbf y.$$

The code explicitly evaluates this expression with `np.linalg.pinv`. NumPy documents the Moore-Penrose pseudoinverse as an SVD-based operation. [3] This meets the requirement to implement regression fitting without using a ready-made regression estimator. It does not claim to reimplement the numerical linear algebra library itself.

Forming $X^\top X$ can worsen conditioning. Direct QR or SVD least-squares solvers are preferable for difficult numerical problems. For this small, scaled, full-rank design, comparison with scikit-learn checks the numerical result.

## Batch gradient descent

The second implementation starts with zero coefficients and repeatedly updates all of them together:

$$\theta_{t+1}=\theta_t-\alpha\frac{1}{n}X^\top(X\theta_t-\mathbf y).$$

The implementation selects $\alpha=0.8/L$, where $L$ is the largest eigenvalue of the training Hessian $X^\top X/n$. This places the step within the convergence range for the quadratic objective. It is a step-size calculation from training data, not a solution for the weights. Training stops when the largest absolute gradient component is at most $10^{-9}$, or after 30,000 updates.

In the supplied run, $L=1.910815$, the learning rate is **0.4186696**, and gradient descent converges after **97 updates**. The final maximum absolute gradient is approximately $9.29\times10^{-10}$. History records initial steps and periodic later steps, including the stopping point.

![Gradient descent loss and gradient norm on training rows](../results/figures/learning_curve.png){width=6.5in}

## Probabilistic interpretation

A Gaussian error model assumes:

$$y_i=\mathbf x_i^\top\theta+\varepsilon_i, \qquad \varepsilon_i\overset{\mathrm{iid}}{\sim}\mathcal N(0,\sigma^2).$$

For fixed positive variance, its negative log-likelihood equals a constant plus the sum of squared residuals divided by $2\sigma^2$. Thus maximizing the Gaussian likelihood with respect to the coefficients yields ordinary least squares. Normality is an assumption for this probability model, not a requirement for the least-squares arithmetic to run. The residual section below checks whether that interpretation is plausible for this dataset.

# Evaluation results

## Comparison on the same test rows

All models use exactly the same training and test design matrices. Because the matrix already contains an intercept column, the scikit-learn benchmark uses `fit_intercept=False`. Scikit-learn's LinearRegression fits an ordinary least-squares model. [4] The mean baseline predicts the training-set mean for every test row.

| Method | Test MSE in lakh squared | Test RMSE in lakh | Test MAE in lakh | Test R² |
|:---|---:|---:|---:|---:|
| Normal Equation | 18.7191 | 4.3266 | 2.0941 | 0.3608 |
| Gradient descent | 18.7191 | 4.3266 | 2.0941 | 0.3608 |
| scikit-learn | 18.7191 | 4.3266 | 2.0941 | 0.3608 |
| Training-mean baseline | 29.2912 | 5.4121 | 2.9373 | -0.0002 |

The Normal Equation training R² is **0.4563**, compared with **0.3608** on the held-out set. Its training RMSE is **3.6943 lakh**, compared with **4.3266 lakh** on the test set. The test MAE corresponds to approximately **INR 209,411**, and test RMSE to approximately **INR 432,656**. The larger RMSE reflects the influence of some large errors. These are aggregate error measures, not guaranteed error bounds for a particular car.

R² compares squared prediction error with variation around the evaluation set's mean. It is not a percentage of cars predicted correctly. The training-mean baseline has slightly negative test R² because the training mean differs from the test mean. The model reduces test RMSE by approximately **20.1 percent** relative to this baseline.

The largest test prediction difference between gradient descent and the Normal Equation is about **INR 0.0031**. The largest difference between the Normal Equation and scikit-learn is about **INR 0.0000000018**. The methods have effectively the same fitted prediction function; their agreement validates optimization, while the test metrics describe the model's predictive limitations.

![Actual and predicted prices on 716 held-out records](../results/figures/actual_vs_predicted.png){width=6.5in}

# Residual analysis

A residual is actual price minus predicted price. A positive residual means underprediction. The plots and diagnostics use the 716 held-out records and preserve the unmodified predictions.

The held-out residual mean is **0.1751 lakh**, skewness is **9.0822**, and excess kurtosis is **146.5119**. Large positive errors contribute a heavy right tail. The Q-Q plot bends sharply away from its Normal reference line. NIST describes this type of marked deviation as evidence that a Normal error assumption is implausible, while emphasizing that other model failures can affect the interpretation. [5]

![Normal Q-Q plot of held-out residuals](../results/figures/residual_qq.png){width=6.4in}

The Shapiro-Wilk statistic is **0.55136**, with a p-value of approximately **3.43 × 10⁻³⁹**. At a conventional 0.05 threshold, the diagnostic rejects Normality. SciPy defines the test's null hypothesis as a Normal data distribution. [6] Because fitted errors can have dependence and omitted structure, the p-value is interpreted alongside the plots, not as a complete test of every model assumption.

Absolute residuals have Spearman correlation **0.3795** with fitted prices. This suggests error size changes across the prediction range. It is a descriptive diagnostic, not a standalone proof of constant-variance failure. The residual scatter and histogram are also included in the app and results folder.

![Residuals against predicted prices](../results/figures/residuals_vs_fitted.png){width=6.4in}

**Practical failure cases.** The linear model produces 41 negative test predictions, or **5.73 percent** of the test set. The results do not replace these with zero. Clipping would change the predictor and its evaluation. The app shows a clear limitation message if the user's prediction is negative. It also flags inputs outside the observed training range and categories with fewer than 30 training examples.

The project fulfils the requirement to check approximate Normality by performing and reporting the check honestly. The outcome is that the assumption does not fit these residuals well. No Gaussian prediction intervals are presented.

# Weights and feature interpretation

The following are original-unit weights in lakh INR, after reversing feature standardization. Distances use units of 10,000 km. Category coefficients compare with the reference levels listed above. The full-precision standardized and original weights are in `model_bundle.json`; `coefficients.csv` also provides descriptions and units.

| Term | Normal Equation | Gradient descent | scikit-learn |
|:---|---:|---:|---:|
| Intercept | 5.7564 | 5.7564 | 5.7564 |
| Age per year | -0.3196 | -0.3196 | -0.3196 |
| Distance per 10,000 km | -0.1123 | -0.1123 | -0.1123 |
| Diesel versus Petrol | 2.7568 | 2.7568 | 2.7568 |
| CNG versus Petrol | 0.0579 | 0.0579 | 0.0579 |
| LPG versus Petrol | 0.3564 | 0.3564 | 0.3564 |
| Dealer versus Individual | 0.2849 | 0.2849 | 0.2849 |
| Trustmark versus Individual | 2.0103 | 2.0103 | 2.0103 |
| Automatic versus Manual | 7.7961 | 7.7961 | 7.7961 |
| Second versus First Owner | -0.4670 | -0.4670 | -0.4670 |
| Third versus First Owner | -0.5885 | -0.5885 | -0.5885 |
| Fourth plus versus First Owner | -0.2175 | -0.2175 | -0.2175 |
| Test Drive versus First Owner | 2.1485 | 2.1485 | 2.1485 |

The table rounds to four decimals, so all three methods appear identical. Within this fitted model, one extra year of age is associated with about **INR 31,959 lower** predicted price, and another 10,000 km with about **INR 11,228 lower**, holding the other included inputs fixed.

The Automatic coefficient is large, about **7.7961 lakh above Manual**, conditional on the included inputs. This does not show that changing a transmission causes that increase. Higher-priced brands, models and trims may be more common among automatic cars and are omitted from this model. The same caution applies to fuel, seller and ownership coefficients. These are conditional model associations, not causal effects.

## A reproducible example

Consider a vehicle manufactured in 2015, driven 50,000 km, with Petrol fuel, an Individual seller, Manual transmission, and First Owner status. Age is 5 years at the reference year. All its categories are reference levels, so their separate indicator contributions are zero:

$$\hat y=5.756446-0.319595(5)-0.112277(5)\approx3.5971\text{ lakh INR}.$$

The app displays approximately **INR 359,709**. With full-precision values, the intercept contributes INR 575,644.64, age contributes INR −159,797.27, and distance contributes INR −56,138.44. Their sum is INR 359,708.93. This example illustrates the equation; it is not an external validation of that vehicle's value.

# Application and reproducibility

The web interface has three sections: the estimator, the model report, and a maths explanation. The estimator accepts the six inputs and lets the user choose either scratch training method. The report shows measured metrics, coefficients and diagnostic figures. The maths section connects the prediction, MSE, Normal Equation and gradient descent.

The app uses Python's standard-library HTTP server and local HTML, CSS and JavaScript. It binds to `127.0.0.1` for local demonstrations. It uses no external fonts, services, API keys or model endpoints. The browser sends JSON to the local Python predictor. Invalid numeric inputs, unsupported categories and malformed requests receive clear errors. The server exposes only declared static routes and diagnostic PNGs.

## Running the supplied project

Use Python 3.12 for the closest reproduction. After extracting the archive and entering its `price_predictor` folder, create a virtual environment and install the pinned dependencies. The README includes both macOS/Linux and Windows commands.

```text
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:8000` in a browser. Pretrained weights and results are included, so no retraining is necessary for the first demonstration. To rebuild the results and run the tests:

```text
python train.py
python -m unittest discover -s tests -v
```

Changing the data, reference year, seed or training procedure creates a new experiment. Regenerate its results and revise the report before presenting them as corresponding to that modified run. Printed PDFs and slides do not update automatically when a model is retrained.

## Verification

The supplied test suite contains 22 passing tests across the numerical pipeline and HTTP application. The checks cover an analytic gradient against finite differences, recovery of a known straight line, agreement with scikit-learn for a rank-deficient design, hand-calculated metrics, constant features, disjoint splits, train-only preprocessing, invalid inputs, negative predictions and additive explanations. HTTP checks cover supported routes, method selection, malformed payloads and file-path restrictions.

The dataset checksum, source-row split, dependency versions and full results make the numerical run inspectable. Checks establish implementation behavior for these cases. They do not establish a reliable current-market valuation product.

# Limitations and further work

The principal limitation is missing price-relevant information. This version omits brand, model, trim, engine specifications, physical condition, accident history, geography and observation date. Price relationships can also be nonlinear or interact, while this baseline uses additive linear terms. Rare categories can give unstable associations, and the dataset's collection process may introduce selection bias.

Future work should begin with better and dated data. Add meaningful features and assess alternatives through cross-validation within the training data. A log-price target, interactions, regularization, or richer models may help, but each changes assumptions and requires proper validation. A new final test set is needed if repeated examination of the existing test results influences model selection. With dates and vehicle identities, a chronological or grouped split can better reflect the intended use.

The conclusion is that both from-scratch solvers are correct for this small design and agree with a standard implementation. The learned price function has limited predictive strength and clearly non-Normal residuals. The app provides a transparent demonstration of regression, evaluation and interpretation while making those limits visible.

# References and attribution

[1] Nehal Birla and collaborators. Vehicle dataset on Kaggle (https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho). Original file `CAR DETAILS FROM CAR DEKHO.csv`. Accessed 30 November 2026.

[2] scikit-learn. Common pitfalls and recommended practices (https://scikit-learn.org/stable/common_pitfalls.html). Guidance on data leakage and preprocessing.

[3] NumPy. numpy.linalg.pinv (https://numpy.org/doc/stable/reference/generated/numpy.linalg.pinv.html). Moore-Penrose pseudoinverse.

[4] scikit-learn. LinearRegression (https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html). Ordinary least-squares comparison estimator.

[5] NIST/SEMATECH. Normality checks for regression errors (https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd445.htm). Residual histograms and Normal probability plots.

[6] SciPy. scipy.stats.shapiro (https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.shapiro.html). Shapiro-Wilk normality test.

[7] Open Data Commons. Open Database License 1.0 (https://opendatacommons.org/licenses/odbl/1-0/) and Database Contents License 1.0 (https://opendatacommons.org/licenses/dbcl/1-0/).

Kaggle lists the dataset license as Database Open Database and Contents Database Contents. The dataset and derived database material retain the source attribution and applicable Open Data Commons terms. See `data/README.md`, `data/provenance.json`, and `results/README.md` for the notice, transformations and exact source checksum.

All reported experimental values come from the bundled `results/metrics.json`, model bundle and test predictions generated by the supplied code. Web references explain the data origin and statistical methods; they are not sources for the experiment's numerical results.
