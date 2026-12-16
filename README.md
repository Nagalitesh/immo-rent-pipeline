# German apartment rent prediction

Predicts the monthly **cold rent (`baseRent`, EUR)** of a German apartment from its listing attributes (regression). Data: \~269k ImmoScout24 rental listings from four snapshots (Sep 2018, May 2019, Oct 2019, Feb 2020).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nagalitesh/immo-rent-pipeline/blob/main/notebooks/01_eda.ipynb)

## Results (held-out test set, 39,981 listings, used once)

| Model | MAE (EUR) | RMSE (EUR) | R² | Median % error | Within ±20% |
| :---- | :---- | :---- | :---- | :---- | :---- |
| Baseline (global median) | 302.7 | 487.4 | \-0.10 | 41.0 | 23.6% |
| **XGBoost (final)** | **76.0** | **134.3** | **0.92** | **8.6** | **84.5%** |

Validation comparison (MAE): Ridge 96.8 · Random Forest 83.5 · HistGradientBoosting 78.1 · XGBoost 76.5. A chronological check (train Sep18-Oct19, test Feb20) gives MAE 80.4 / R² 0.91. Main weaknesses: expensive flats (\> 2,000 EUR) are under-predicted, and the biggest absolute errors are in Munich, Stuttgart, Frankfurt, Berlin and Hamburg. See `notebooks/04_evaluation.ipynb`.

## Repository layout

```
notebooks/   01_eda · 02_preprocessing_features · 03_modelling · 04_evaluation · 05_demo
src/         config · data_load · data_prep · features · train · evaluate · predict
app/app.py   Gradio demo
tests/       unit tests (pytest)
run_pipeline.py   CLI: prep -> tune -> train -> evaluate
reports/     figures/ and metrics/ (CSV/JSON results)
models/      saved models (xgboost.joblib is the final model)
data/        raw/ and processed/ (git-ignored, see below)
```

## Data

&nbsp;Source: the ImmoScout24 "Apartment rental offers in Germany".

Dataset: [Apartment rental offers in Germany](https://www.kaggle.com/datasets/corrieaar/apartment-rental-offers-in-germany) . License:Data files © Original Authors&nbsp;

## Run in Google Colab

1. Clone the repo into your Drive so work survives session resets:

```py
from google.colab import drive; drive.mount('/content/drive')
!git clone https://github.com/Nagalitesh/immo-rent-pipeline.git /content/drive/MyDrive/immo-rent-pipeline
```

2. Open the notebooks in order (the first cell mounts Drive, installs `requirements.txt` and sets the paths; edit `REPO` if you cloned elsewhere). Each notebook can use **Runtime \-\> Restart and run all**.  
3. Fitted models are cached in `models/`, so a re-run (or a reconnect) does not retrain unless `RETRAIN = True`.

## Run locally / from the command line

```sh
pip install -r requirements.txt
python run_pipeline.py prep       # clean raw data -> data/processed/clean.parquet
python run_pipeline.py tune       # small XGBoost random search (~2 min on 1 CPU)
python run_pipeline.py train      # fit all models (~3 min on 1 CPU)
python run_pipeline.py evaluate   # validation table + final test metrics
pytest -q                         # unit tests
python app/app.py                 # Gradio demo
```

## Method in brief

- **Target:** `log(1 + baseRent)`, predictions converted back to EUR (target is strongly right-skewed).  
- **Cleaning:** drop duplicates and implausible rows (rent outside 100-5,000 EUR, space outside 10-300 m², \> 10 rooms, rent per m² outside 2-60 EUR); impossible feature values (e.g. construction year 2090\) become missing, not dropped.  
- **Leakage control:** `totalRent` and `baseRentRange` are excluded (derived from the target), as are `serviceCharge` and `heatingCosts`. Split 70/15/15 **before** any fitting; imputers, scalers and encoders live inside the sklearn `Pipeline`, and the high-cardinality location columns use cross-fitted target encoding.  
- **Models:** global-median baseline, Ridge, Random Forest, HistGradientBoosting, XGBoost (small random search, 3-fold CV).  
- **Interpretation:** permutation importance, SHAP, and error analysis by state, price band, flat size, condition and district.  
- All random seeds are fixed (`SEED = 42` in `src/config.py`).

## Limitations

Asking rents from 2018-2020 (retrain before any real use) · coarse location (no coordinates) · free-text description columns unused · no prediction intervals. The demo is an estimator, not a replacement for official rent indices (*Mietspiegel*).

## Demo video

<link here>