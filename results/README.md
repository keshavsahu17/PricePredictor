# Reproducible run outputs

Run `python train.py` from the project root to recreate these files with seed 42 and a fixed reference year of 2020. The shipped app uses this saved training-split model; it is not secretly refitted on the test rows.

| File | Purpose |
|---|---|
| model_bundle.json | JSON model weights, fitted preprocessing statistics, input schema, category baselines, and validation metadata |
| metrics.json | Train and test metrics, optimizer status, residual checks, raw-scale coefficients, limitations, and one example prediction |
| split_indices.json | Disjoint train/test source row numbers, zero-based without the CSV header |
| coefficients.csv | Original-scale INR and lakh coefficients, standardized coefficients, units, and plain-language explanations |
| training_history.csv | Recorded gradient descent iterations, half-MSE, and gradient infinity norm |
| test_predictions.csv | Actual price, predictions for all models, and residuals for each held-out listing, in INR |
| cleaned_data.csv | Complete in-scope cleaned database before splitting; supplied so transformations are auditable |
| figures | Six diagnostic PNGs reproduced by the training script |

## Units and residual definitions

Model targets are in lakh INR: 1 lakh = 100,000 INR. JSON metrics use MSE in lakh INR squared, RMSE and MAE in lakh INR, and dimensionless R². Multiply MSE by 10,000,000,000 to convert to INR squared. Multiply RMSE and MAE by 100,000 to convert to INR. Price outputs and contributions exposed to the app are in INR.

Residual = actual price minus predicted price. Residual tests use all 716 held-out rows. No negative predictions are clipped, and no expensive observations are discarded. The 41 negative held-out predictions and non-Normal residuals are reported as limitations rather than hidden.

The Normal Equation and gradient descent both minimize ordinary least squares. Agreement with scikit-learn verifies numerical implementation; it does not demonstrate that the model's feature set is adequate for real-world pricing.

## Data attribution

Contains information from **Vehicle dataset**, by **Nehal Birla and collaborators**: https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho . Data and derived database files are made available under ODbL 1.0, https://opendatacommons.org/licenses/odbl/1-0/ , with the Database Contents License 1.0, https://opendatacommons.org/licenses/dbcl/1-0/ . See `data/README.md` for the complete attribution, file hash, and transformation description.
