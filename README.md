# PV Forecasting Project

## Pipeline:
- EDA (Exploratory Data Analysis): basic data exploration and visualization.
- Cleaning: for basic SCADA data cleaning (removal of NaNs, duplicates, negative power, invalid irradiance values).
- Filtering: domain-specific prefilters (irradiance ranges, night rule, capacity checks, PR sanity).
- Training: XGBoost-based regression with parameter tuning and feature importance reporting. 

## Usage (run_steps.py):
- Import data (from io_utils.py).
- Run EDA on raw datasets (saved in outputs/eda_raw_*).
- Apply cleaning and filtering rules.
- Train an XGBoost model with parameter tuning.
- Print feature importances.
- Optionally save models and reports under outputs/ (if SAVE=True).

## Current capabilities:
- EDA visualizations (time series, histograms, boxplots, correlation matrix).
- Automated data cleaning & filtering.
- XGBoost training with hyperparameter tuning.
- Model evaluation (MAE, MSE, RMSE, R², NMAE, NRMSE).
- Feature importance ranking.