# California Home Price Prediction

*Data science internship project (IDX Exchange).*

## Project Overview
How much will a California home sell for? This project cleans real home-sale
data, builds new features, and compares five models that predict a single-family
home's final sale price (`ClosePrice`) from its characteristics and recent local
sales.

The best model (LightGBM) has a **median error of about 7.3%** on a month of sales
it never saw during training or tuning, and puts **about 62% of homes within 10%**
of their actual sale price. That could help buyers, sellers, and lenders estimate
a home's value.

A simplified version of the model is also available as a small
[Streamlit app](#prediction-app) (four inputs, no location).

## Results at a Glance
Scored on the test set: **10,472 homes sold in October 2026**. Each model uses the
training window that scored best on validation (September 2026), never on test.

| Model | Training window | Test R² | Test MdAPE | Test MAPE | Within 10% |
|-------|-----------------|---------|------------|-----------|------------|
| Linear Regression (baseline) | 27 months | 0.789 | 14.1% | 19.8% | 37.0% |
| Decision Tree | 27 months | 0.738 | 9.9% | 17.4% | 50.4% |
| Random Forest | 27 months | 0.855 | 8.1% | 13.5% | 57.5% |
| XGBoost | 30 months | 0.876 | 7.3% | 11.7% | 62.0% |
| **LightGBM (best on validation)** | 30 months | **0.881** | **7.3%** | 11.8% | 61.7% |

**MdAPE** is the median absolute percentage error: half of all homes were predicted
more accurately than this. **Within 10%** is the share of homes predicted within
10% of the actual price.

- LightGBM and XGBoost are a statistical tie (paired bootstrap, 95% interval for
  the MdAPE difference: -0.13 to +0.15 points). LightGBM was picked because it
  scored slightly better on validation.
- The gap between the best model and the linear baseline is real: MdAPE drops by
  6.8 points (-48%), 95% interval -7.1 to -6.5.
- Feature engineering helped a lot. For linear regression (27-month window),
  test R² rose from 0.67 to 0.79 and MdAPE fell from 22.8% to 14.1%.
- A straight-line model is not enough. The linear baseline's median error is
  roughly 15–16% for both the cheapest and the priciest fifth of homes,
  versus about 7% and 11% for LightGBM. (Before feature engineering, the linear
  model also produced some negative predicted prices; after it, none appear
  in the test month.)
- Longer training windows generally helped. The best windows were 27 and 30
  months, the top of the range tested, so more history might help further.

### Accuracy by price band (LightGBM, test set)
| Price band (quintile) | Median error | Median bias |
|-----------------------|--------------|-------------|
| $0.02M–$0.55M | 7.2% | +1.8% |
| $0.55M–$0.77M | 5.5% | +0.7% |
| $0.77M–$1.05M | 6.1% | +0.2% |
| $1.05M–$1.63M | 8.0% | -1.8% |
| $1.63M–$30M | 10.8% | -4.4% |

Mid-priced homes are predicted best. The most expensive homes are hardest and
tend to be underpredicted (negative bias).

## Data Source
The data comes from CRMLS (California Regional Multiple Listing Service) and was
provided through my data internship with IDX Exchange. I used **34 months of
sold-property records, January 2024 through October 2026**, one CSV per month
(`CRMLSSold<YYYYMM>.csv`).

Each row is one sold property. The target is `ClosePrice`. I kept only rows where
`PropertyType` is "Residential" and `PropertySubType` is "SingleFamilyResidence"
(about 380,000 rows before cleaning).

The raw data and access credentials are **not included**. The data was provided
through the internship and is not mine to redistribute. Column definitions are in
the provider's *Trestle Property MetaData* document.

## Repository Contents
| File | What it does |
|------|--------------|
| `01_exploration.ipynb` | Size, column types, missing values, distributions, correlations |
| `02_preprocessing.ipynb` | Cleaning, leakage guard, train/validation/test splits for each window |
| `feature_engineering.ipynb` | Builds new features, including school districts; saves a dataset per window |
| `03_baseline_model.ipynb` | Linear regression, before vs. after feature engineering |
| `04_model_comparison.ipynb` | Decision tree and random forest with grid search |
| `05_advanced_models.ipynb` | XGBoost and LightGBM with grid search |
| `06_evaluation.ipynb` | Final metrics, bootstrap significance test, error by price band |
| `train_app_model.py` | Trains the small model the app serves and saves it to `models/avm_app_model.joblib` |
| `app.py` | Streamlit app: enter four home details, get an estimated price |

## Methodology

### 1. Exploration (`01`)
Checked row counts, nulls, duplicates, and distributions of `ClosePrice`,
`LivingArea`, bedrooms, bathrooms, and lot size. Price and size are heavily
right-skewed with extreme outliers (for example, a 123,764 sq ft living area), so
cleaning rules were needed before modeling.

### 2. Cleaning (`02`)
- Dropped rows with a missing or zero price, exact duplicates, sales that closed
  before the listing date, and non-California addresses.
- Set impossible values to missing rather than guessing: zero bedrooms, baths, or
  living area; living area under 150 sq ft; negative or extreme parking counts;
  lot sizes outside 500 sq ft to 100 acres; main-level bedrooms exceeding total
  bedrooms.
- Dropped prices under $10,000 or over $50,000,000.
- Repaired coordinates where a missing minus sign put a home outside California
  (23 rows); set the rest of the bad coordinates to missing.
- Merged three overlapping lot-size columns into one (square feet).
- Converted HOA fees of any billing frequency to a monthly amount.
- Dropped columns that were more than 90% empty.
- Cleaning removed roughly 0.05% of rows.

**Leakage guard.** Anything that only exists once a sale happens, or that is not
known for an arbitrary address, is never a feature: list price, original list
price, days on market, contract and close dates, agent and office fields, and
buyer fields. The goal is a model that could value any home, not one that
reads the listing price back.

### 3. Train / validation / test split
The split is by time, not random, to mimic real use: predict next month's sales
from earlier months.

- **Test:** October 2026 (the most recent month).
- **Validation:** September 2026. All tuning and model selection happen here.
- **Training:** the *X* months immediately before validation. *X* is a tunable
  choice, so every model was run with X = 6, 9, 12, ..., 30.

Imputation, scaling, clustering, and encoding are all fit on the training window
only, so nothing from validation or test leaks into training.

### 4. Feature engineering (`feature_engineering.ipynb`)
The final model uses **81 input columns**, grouped as:

- **Original cleaned fields (32):** living area, bedrooms, baths, lot size, year
  built, garage and parking, stories, pool/view/fireplace flags, HOA fee,
  levels and flooring flags, coordinates, ZIP code.
- **Missing-value flags (10):** whether a value was blank before filling it.
- **Property features (18):** age at sale, age squared and age band, log living
  area and lot size, living-to-lot ratio, square feet per bedroom and bath,
  baths per bedroom, amenity count, log HOA fee, and similar.
- **Seasonality and trend (4):** month (sine/cosine), quarter, months since the
  training window began.
- **School districts (2):** each home's coordinates are spatially joined to the
  CA School District Areas 2024-25 boundaries (99.9% matched); district
  enrollment and percent economically disadvantaged are used.
- **Recent local prices (8):** median price per square foot of past sales in the
  home's ZIP code and county over the previous 12 months, a 3-month county
  momentum measure, and a rough value estimate (living area x local price per
  square foot). These look **backward only**, starting one month before each
  sale, so a sale never sees its own month or later.
- **Target-encoded categories (7):** city, ZIP, county, high school district, MLS
  area, school district, and 80 map zones from k-means on coordinates. Encoded
  on log price with 5-fold cross-fitting so a home never sees its own price.

### 5. Models and tuning (`03`–`05`)
| Model | Tuning |
|-------|--------|
| Linear Regression | None (baseline) |
| Decision Tree | Grid search: depth, min samples to split, min samples per leaf (36 combinations) |
| Random Forest | Grid search: trees, depth, features per split, min samples per leaf (54 combinations) |
| XGBoost | Grid search of 32 combinations on the 24-month window; best parameters reused for every window; up to 1,500 trees with early stopping on validation |
| LightGBM | Same setup as XGBoost |

Every candidate is fit on training data and scored on validation. The final model
for each family is the window and hyperparameters with the best validation MdAPE.
Test results are reported only, never used to choose. Both boosting models ended
up preferring a log-transformed target. The random seed is 42 throughout.

### 6. Evaluation (`06`)
Metrics: R², MAPE, MdAPE, sMAPE, MAE, RMSE, MASE (versus predicting the training
median price), and the share of homes within 10%. MdAPE is the headline metric
because MAPE is pulled up by a small number of badly missed homes. The notebook
also runs a paired bootstrap (1,000 resamples) to check whether gaps between
models are real, and breaks error down by price quintile.

### What drives the predictions
For LightGBM, the single most important feature by far is the rough value
estimate built from recent local sales (about 69% of total gain, plus another
10% for its log version), followed by the target-encoded ZIP code (about 9%).
In other words, the model works much like an automated appraisal: it starts from
what similar nearby homes recently sold for and adjusts for this home's size,
age, and features.

## Limitations
- **One test month.** All results come from a single month (October 2026). A
  rolling backtest on several earlier cutoffs would show how stable the accuracy
  is, and has not been done.
- **Overfitting gap.** The boosted models score about 0.96–0.98 R² on training
  data versus 0.88 on test.
- **Top of the market.** The most expensive homes have the largest errors and are
  underpredicted by about 4% on average.
- **Needs recent local sales.** The most important features come from prior
  months' sales in the same ZIP and county. Accuracy will fall for areas with
  few recent sales, and the model must be rebuilt as new data arrives.
- **The app is a simplified model.** It uses four inputs and no location, so it
  is less accurate than the main model and should be treated as a rough estimate.
- **Before/after feature comparison is not perfectly clean.** The feature
  engineering step drops a few rows with missing coordinates or living area, so
  the "before" and "after" runs were scored on slightly different test sets
  (10,568 vs. 10,472 homes).
- **Cleaning choices** (rows removed, values filled in) could affect results.
- **Scope.** Findings apply to this time period and to single-family homes in
  California. The models show association, not what causes prices to change.

## Reproducibility

### Setup
1. Clone the repo and install packages (a recent Python 3, 3.10 or newer, is
   recommended):
   ```bash
   pip install -r requirements.txt
   ```
2. Get the raw CRMLS sold-property files (access requires permission from the
   data provider). Put them in `data/sold/raw/` and **keep the original file
   names**: the month is read from the six-digit `YYYYMM` in each name.
3. For the school district features, download the *California School District
   Areas 2024-25* shapefile from data.ca.gov and place it at
   `data/DistrictAreas2425/DistrictAreas2425.shp`. If the file is missing, that
   step skips itself and the school-district features are left out, so results
   will differ slightly.

### Run order
Run the notebooks **in this order** (later ones read files the earlier ones
create):

1. `01_exploration.ipynb`
2. `02_preprocessing.ipynb`
3. `feature_engineering.ipynb`
4. `03_baseline_model.ipynb`
5. `04_model_comparison.ipynb`
6. `05_advanced_models.ipynb`
7. `06_evaluation.ipynb`

```bash
jupyter notebook
```

To launch the prediction app after that, see [Prediction App](#prediction-app).

### Things to know
- **Runtime.** The first run of `04` and `05` is slow because of the grid
  searches (the random forest grid is 54 fits per window; each boosted-model fit
  takes about a minute). The best parameters are saved to JSON files
  (`tree_forest_grid_best_params.json`, `gbm_grid_best_params.json`), and later
  runs reuse them. Set `TUNING_MODE = "tune"` at the top of those notebooks to
  redo the search.
- **Test month.** `TEST_MONTH` (2026-10) and the validation month are set at the
  top of `02` and `feature_engineering`. To score a different month, change them
  there and rerun from `02`.
- **File encodings.** Some monthly files are not UTF-8; `02` falls back to
  `cp1252` automatically.
- **Outputs.** Cleaned data goes to `data/sold/`, per-window feature sets to
  `fe_outputs/train_<X>m/`, and final metrics to `evaluation_outputs/`
  (`metrics_summary.csv`, `bootstrap_vs_baseline.csv`, error by price band).
  The `.gitignore` excludes CSV files, so these are regenerated, not stored.

## Prediction App
`app.py` is a Streamlit app for quick estimates. You enter **living area,
bedrooms, bathrooms, and lot size** (square feet or acres; lot size can be left
blank), click **Estimate price**, and get a predicted close price with a typical
range (the model's median test error above and below the estimate).

### Launch it
```bash
pip install -r requirements.txt     # includes streamlit
python train_app_model.py           # one-time: builds models/avm_app_model.joblib
streamlit run app.py                # opens the app in your browser
```
`train_app_model.py` needs two files from the notebooks, so run those first:
- `data/sold/cleaned_model_input.csv`, created by `02_preprocessing.ipynb`
  (required).
- `gbm_grid_best_params.json`, created by `05_advanced_models.ipynb`. If it is
  missing, the script prints a message and falls back to untuned LightGBM
  defaults.

If the model file does not exist, the app shows an error telling you to run the
training script. Training options (defaults shown):
```bash
python train_app_model.py --test-month 2026-10 --val-month 2026-09 --train-months 24
```
When it finishes, the script prints test-month R², MAPE, MdAPE, and MAE for the
app model next to a linear regression baseline. The same numbers appear in the
app under **About this model**.

### How the app model differs from the main model
| | Main model (notebooks 05–06) | App model |
|---|---|---|
| Inputs | 81 features | 4: living area, beds, baths, lot size |
| Location | ZIP/county price history, coordinates, school district, and more | **None** |
| Algorithm | LightGBM, 30-month window | LightGBM, 24-month window, tuned parameters from notebook 05 |
| Outlier handling | Cleaning rules from `02` | Same, plus prices outside the training window's 0.5th–99.5th percentile are dropped from train, validation, **and test** |

- **Expect lower accuracy than the headline results.** With no location, the app
  cannot tell a $900K home in one city from a $400K home in another with the
  same size. It is a convenience tool, not the best model.
- **Its test numbers are not comparable to the main results table.** The app
  model is scored on a test month with the most extreme 1% of prices removed
  and on a different set of rows, so use its numbers only to compare against its
  own linear regression baseline.
- **The app warns, but does not block,** when an input is outside the typical
  training range, when the price estimate is outside the trained price range, or
  when inputs look implausible (for example, very high bathrooms relative to
  bedrooms).
- **The model file is built from your local data** and records the library
  versions used. Retrain it (`python train_app_model.py`) after refreshing the
  data, or if you change library versions. It is not excluded by `.gitignore`;
  decide whether to commit it or add `models/` to `.gitignore`.

## Tools & Libraries
Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, GeoPandas, matplotlib,
seaborn, Jupyter Notebook, Streamlit, joblib
