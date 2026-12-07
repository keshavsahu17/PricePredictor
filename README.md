# Price Predictor using Linear Regression from Scratch

Complete Project 9 submission package using the CarDekho used-car dataset. Includes the Python app, two scratch regression solvers, scikit-learn comparison, real data, trained results, tests, report, presentation, and implementation/maths guide.

## Run the app

Use **Python 3.12**. Extract this folder before running commands.

**macOS / Linux**

```bash
cd price_predictor
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

**Windows PowerShell**

```powershell
cd price_predictor
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

If activation is blocked, run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.\.venv\Scripts\python.exe app.py` directly. Open **http://127.0.0.1:8000**. Stop with Ctrl+C. If the port is busy: `python app.py --port 8001`.

The pretrained model is included. After dependencies are installed, no internet, account, API key or dataset download is needed. The server is for local demonstrations.

## Reproduce training and evaluation

```bash
python train.py
python -m unittest discover -s tests -v
```

The default run uses seed 42, a 20% held-out split, a fixed 2020 reference year and the bundled CSV. Training recreates the artifacts in `results/`. The 22 tests cover numerical correctness, leakage safeguards, explanations, validation and HTTP behavior.

## Actual measured results

4,340 original rows become 3,576 usable rows after 763 duplicate removals and exclusion of the single Electric record. Training uses 2,860 rows and testing uses 716. The design matrix has 13 columns including the intercept.

| Method | Test MSE (lakh INR squared) | Test RMSE (lakh INR) | Test MAE (lakh INR) | Test R² |
|---|---:|---:|---:|---:|
| Normal Equation | 18.7191 | 4.3266 | 2.0941 | 0.3608 |
| Gradient descent | 18.7191 | 4.3266 | 2.0941 | 0.3608 |
| scikit-learn | 18.7191 | 4.3266 | 2.0941 | 0.3608 |
| Training-mean baseline | 29.2912 | 5.4121 | 2.9373 | -0.0002 |

Gradient descent converges in 97 updates. Its predictions differ from the Normal Equation by at most about INR 0.0031 on the test set. The residuals are strongly non-Normal (Shapiro-Wilk p about 3.43e-39), and 41 held-out predictions are negative. The raw predictions are preserved; the app flags those limitations.

**Historical scope:** 2020 is a fixed age-reference assumption because observation dates are absent. This is an educational estimate of the historical data relationship, not a current-market quotation. Six inputs omit brand, model, condition and location. Coefficients describe associations rather than causal effects. R² is not a percentage accuracy score.

## Example input

2015, 50,000 km, Petrol, Individual, Manual, First Owner should produce approximately **INR 359,709** with either scratch solver. The app shows each additive contribution.

## Files to read

- `docs/Project_Report.pdf` and `.docx`: methodology, actual findings, coefficient table, residuals and limits.
- `docs/Implementation_and_Maths_Guide.pdf` and `.docx`: setup for Windows/macOS/Linux, file guide, implementation walkthrough, maths and viva guidance.
- `docs/Price_Predictor_Presentation.pptx`: 14 editable presentation slides with speaker notes.
- `docs/MATHS_EXPLAINED.md`: the mathematical explanation in source form.
- `docs/PROJECT_REPORT.md` and `docs/IMPLEMENTATION_GUIDE.md`: editable source text for the accompanying documents.
- `price_model/linear.py`: the two explicit fitting algorithms, gradient and metric definitions.
- `price_model/preprocessing.py`: cleaning, split and training-only feature preparation.
- `price_model/predictor.py`: loading, validation and coefficient explanations.
- `results/`: full-precision model, audit, row split, predictions, coefficients, learning history and figures.
- `data/README.md` and `data/provenance.json`: source attribution, license links and checksum.

The report and slides describe the included default run. They do not update automatically after a retraining or code change.

## What from scratch means here

The regression equations, batch optimization loop, feature preparation, split and evaluation metrics are written in Python and NumPy. NumPy supplies basic linear algebra, including the pseudoinverse. Scikit-learn is used only for the comparison in `train.py` and relevant numerical tests. SciPy supplies the residual test and Q-Q quantiles. This does not claim to implement NumPy's matrix factorization algorithms from scratch.

## Data attribution

Source: Nehal Birla and collaborators, Vehicle dataset on Kaggle (https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho), `CAR DETAILS FROM CAR DEKHO.csv`. Kaggle lists Open Database License / Database Contents License. The original and derived database materials retain their source terms and attribution; see the notices in `data/` and `results/`. No third-party ownership or current-market validation is implied.
