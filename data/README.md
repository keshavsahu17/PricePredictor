# Dataset provenance and permitted scope

The included `cardekho.csv` is the unmodified **CAR DETAILS FROM CAR DEKHO.csv** member of Nehal Birla and collaborators' **Vehicle dataset** on Kaggle.

- Dataset page: https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho
- Original download endpoint: https://www.kaggle.com/api/v1/datasets/download/nehalbirla/vehicle-dataset-from-cardekho
- Retrieved on 30 November 2026.
- Original file name: `CAR DETAILS FROM CAR DEKHO.csv`.
- Original byte length: 354,635 bytes.
- SHA-256: `454fe4ea4f6d2af973493287abf0631006a32bd4f462103e4dfcffa75d721edf`.
- Dimensions: 4,340 rows and eight columns. Prices are interpreted as Indian rupees in this educational project.

## Attribution and data license

Contains information from **Vehicle dataset**, by **Nehal Birla and collaborators**, made available at the dataset page above under the **Open Database License (ODbL) 1.0**. The Kaggle data card identifies its license as **Database: Open Database, Contents: Database Contents**.

- Open Database License 1.0, full legal text: https://opendatacommons.org/licenses/odbl/1-0/
- Database Contents License 1.0, full legal text: https://opendatacommons.org/licenses/dbcl/1-0/

The included source CSV retains that data license. The derived database files `results/cleaned_data.csv` and `results/test_predictions.csv`, and the row-selection information in `results/split_indices.json`, are also made available under ODbL 1.0 with the Database Contents License for the underlying contents. Retain this attribution and these license links when sharing them. The project's source-code license does not replace the data license.

## Cleaning and reference assumptions

The default run removes 763 exact duplicates and the sole Electric record, giving 3,576 in-scope rows. Electric vehicles are outside the supported scope because one observation cannot support a useful fuel adjustment. No price outliers are deleted or winsorized. No predictor missing values occur in this supplied CSV, but the code implements training-only median and mode imputation for compatible future files.

The CSV has no listing timestamps. Its manufacture years range from 1992 to 2020. For a reproducible classroom model, `age_years = 2020 - year`. **2020 is a declared reference-year assumption, not a verified observation date for every listing.** Do not substitute the current year while using these trained weights and describe the resulting output as a current valuation.

The identifier-like `name` column is retained for source auditing and duplicate removal but is not used by this six-input baseline model. That omission, and the absence of condition, location, engine, and other details, limit accuracy.

## Data dictionary

| Column | Interpretation in this project |
|---|---|
| name | Listing's make/model text; retained for audit, excluded as a predictor |
| year | Manufacture year; converted to age at the fixed reference year |
| selling_price | Target price in INR; divided by 100,000 for model training |
| km_driven | Distance driven in kilometres; divided by 10,000 for interpretation |
| fuel | Petrol, Diesel, CNG, LPG; Electric record excluded |
| seller_type | Individual, Dealer, Trustmark Dealer |
| transmission | Manual or Automatic |
| owner | First Owner, Second Owner, Third Owner, Fourth & Above Owner, Test Drive Car |

Predictions reflect associations in these historical listings. They are not guaranteed transaction prices or live quotations.
