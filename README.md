# USA Real Estate Price Prediction

University project completed for the Data Science course at Yerevan State University.
An end-to-end machine learning notebook for exploring and modeling home sale prices across the United States.

The project starts with a large Kaggle real-estate dataset, takes a reproducible sample because the full CSV is memory-intensive, cleans and prepares the listing data, and compares several regression models on a held-out test set. It also includes exploratory charts and a tuned LightGBM experiment.

The main analysis is in [`real_estate_analysis.ipynb`](real_estate_analysis.ipynb).

## What the notebook does

- Loads a ZIP archive containing the real-estate CSV directly, so a large extracted CSV does not need to be stored in the repository.
- Reads the data in chunks and randomly samples 7% of the rows for a reproducible sample of roughly 156,000 listings.
- Explores missing values, duplicate rows, price distributions, listing locations, and numeric relationships.
- Removes duplicates and clearly invalid prices or house sizes.
- Builds useful derived features such as total rooms, house-to-lot ratio, and previous-sale year and month.
- Prevents address leakage by keeping listings with the same state, ZIP code, and street together when creating the train/test split.
- Compares Median Baseline, Ridge, Random Forest, XGBoost, LightGBM, CatBoost, and tuned LightGBM models.
- Reports MAE, RMSE, and R² to make the tradeoffs between the models easy to compare.

## Models

| Model | Setup |
| --- | --- |
| Median Baseline | Median training price used as the prediction |
| Ridge | Robust-scaled numeric features and encoded categorical features |
| Random Forest | 70 trees, depth limited to 16 |
| XGBoost | Histogram-based boosted trees |
| LightGBM | 250 boosted trees with 31 leaves |
| CatBoost | Native handling of categorical location features |
| LightGBM (tuned) | Grid search over tree count and leaf count |

## Project structure

```text
.
├── real_estate_analysis.ipynb  # Analysis, preprocessing, training, and results
├── requirements.txt            # Python dependencies
└── .gitignore                  # Excludes ZIP and CSV data files
```

## Requirements

- Python 3.9 or newer
- Jupyter Notebook or JupyterLab
- Enough memory to hold roughly 156,000 sampled listings while running the models

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/VaheSafariann/usa-real-estate-ml.git
cd usa-real-estate-ml
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
python -m pip install jupyter
```

### 4. Add the dataset

Download the USA Real Estate dataset ZIP from Kaggle, then place the ZIP file in the project root. The notebook detects a real-estate ZIP automatically and reads the CSV from inside the archive.

No CSV should need to be extracted manually. Both `*.zip` and `*.csv` files are ignored by Git, so downloaded data will not be added to the repository accidentally.

### 5. Run the notebook

```bash
jupyter notebook real_estate_analysis.ipynb
```

Run the cells from top to bottom. The notebook uses `n_jobs=4` for applicable estimators and may take longer on machines with limited CPU or memory.

## How the data is prepared

The notebook uses these main cleaning rules:

- Drops duplicate listings.
- Keeps prices at or above $1,000.
- Keeps house sizes from 100 to 30,000 square feet, while preserving missing sizes.
- Normalizes bedroom and bathroom counts that fall outside 0–30.
- Replaces negative lot sizes with missing values.
- Trims location text and converts empty strings to missing values.
- Adds `total_rooms`, `house_to_lot_ratio`, `price_per_sqft`, `sold_year`, and `sold_month`.

`price_per_sqft` is created for analysis and derived after the target is known. It should not be used as a predictive feature in a deployed model unless the target leak is addressed.

## Train and test setup

The standard split is address-aware: listings sharing a state, ZIP code, and street are kept in the same split. This is a stronger check against accidental address-level duplication than a completely random row split.

Each model is evaluated on MAE, RMSE, and R²:

- **MAE**: average absolute price error, in USD
- **RMSE**: error metric that penalizes large mistakes more heavily
- **R²**: proportion of target variance explained by the model

The comparison table and chart are produced inside the notebook.

## Reproducibility

The notebook fixes the random seed at `42` and reuses it for sampling, train/test splitting, tree-based models, and tuned search.

For consistent results:

- Use the same dataset ZIP and CSV version.
- Keep the default 7% sample fraction.
- Run the notebook from the project directory.
- Use the same dependency versions where exact numeric outputs are important.

## Notes and limitations

- This is an experimental analysis notebook, not a production-ready price API or valuation service.
- A 7% sample is used to keep the project practical on ordinary machines; model quality may change with the full dataset or a different sample.
- Listing data can contain outdated, incomplete, or location-dependent prices.
- OneHotEncoding and OrdinalEncoding choices differ across models, so model comparisons reflect both algorithms and feature pipelines.
- The notebook is intended for learning and exploratory modeling rather than appraising real properties or making financial decisions.

## License

No license is currently included in this repository. Add a license before using the project in a way that requires distribution, modification, or commercial reuse.
