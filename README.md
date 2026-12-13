# Predicting Late Deliveries in Global Health Supply Chains

CSE 881 (Data Mining) course project, Michigan State University, Fall 2026.
Team: Rohan Rathi, Roshan Jangid, Eduardo Ferdinandi de la Parte.

We predict whether an order line of USAID's GHSC-PSM health commodity deliveries will arrive more than 7 days after the
original agreed delivery date. A prediction is made at five steps of each order (order entry, USAID approval, PO release,
goods available, pick-up) using only what is known at that step. Our main model is a discrete-time survival model with a
logistic hazard, implemented from scratch in NumPy.

## Quick start (sample data, about 5 minutes)

```bash
git clone https://github.com/aarjayy24/cse881-late-delivery-prediction.git
cd cse881-late-delivery-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cd notebooks
jupyter nbconvert --to notebook --execute --output 04_models_sample_run.ipynb 04_models.ipynb
```

The repo only holds a **20% sample** of the cleaned data: `data/sample/lines_sample.parquet` (6,393 order lines, whole
orders sampled within each of the train / validation / test periods, same 97 columns as the full file). When the full
file `data/processed/lines_clean.parquet` is not there, `04_models.ipynb` uses the sample automatically and writes all
its tables, figures and model files to `outputs_sample/`. Numbers on the sample are noisier than in the report, since the
test set is 5 times smaller.

The notebook saved in the repo shows the outputs of the run on the **full** data (the numbers in our report).

## Folder layout

| Path | What it is |
|---|---|
| `notebooks/04_models.ipynb` | All models and results: baselines, our survival model, evaluation, LPI check (saved with full-data outputs) |
| `notebooks/CSE881_Project_S2_v2.ipynb` | Preprocessing: label, cleaning, leakage removal, joins, features, time split → `data/processed/lines_clean.parquet` |
| `data/sample/` | 20% sample of the cleaned data, enough to run the modelling notebook |
| `scripts/collect_*.py` | Data collection: GHSC-PSM deliveries, country details, LPI, weather (Open-Meteo), health indicators |
| `prototype/` | Streamlit dashboard (`app.py`) and the trained model and rows it needs (`model/`, `data/`) |
| `figures/` | Figures used in the report and slides |

## Dashboard

```bash
streamlit run prototype/app.py
```

It loads our trained survival model (`prototype/model/`) and the 2021–2023 order lines (`prototype/data/`) and computes
P(late) live, so the what-if controls (mode, fulfilment, days to deadline) re-score a line instantly.

## Full reproduction

```bash
# 1. download the data (GHSC-PSM from the Internet Archive, World Bank, Open-Meteo)
python scripts/collect_ghsc.py
python scripts/collect_countries.py
python scripts/collect_lpi.py
python scripts/collect_weather.py      # slow: the weather API is rate-limited
python scripts/collect_health.py

# 2. preprocessing, then models (run all cells, in this order)
cd notebooks
jupyter nbconvert --to notebook --execute --inplace CSE881_Project_S2_v2.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_models.ipynb   # about an hour
```

With the full data, `04_models.ipynb` writes the result tables to `data/processed/`, the figures to `figures/`, and the
trained survival model plus the dashboard rows to `prototype/`.

## Data sources

- USAID GHSC-PSM Health Commodity Delivery Dataset (public, snapshot of 11 June 2024 from the Internet Archive)
- World Bank: Logistics Performance Index, World Development Indicators, country classifications
- Open-Meteo historical weather API
