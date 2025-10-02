import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ----------------- Metrics -----------------
def regression_metrics(y_true, y_pred, prefix=""):
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)
    rng  = (np.max(y_true) - np.min(y_true)) or np.nan
    nmae  = mae  / rng if np.isfinite(rng) and rng > 0 else np.nan
    nrmse = rmse / rng if np.isfinite(rng) and rng > 0 else np.nan
    out = {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2,
           "NMAE": nmae, "NRMSE": nrmse}
    print((prefix + " " if prefix else "") + f"metrics: {out}")
    return out

# ----------------- Train + Validate -----------------
def model_validate(model, param_grid, x_train, y_train, 
                   model_name, k_folds=4, scoring='neg_mean_squared_error'): 
    y_train = np.asarray(y_train).ravel()
    cv = TimeSeriesSplit(n_splits=k_folds)

    gs = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        refit=True,
        n_jobs=-1,
        verbose=0
    )
    gs.fit(x_train, y_train)

    print(f'[{model_name}] Best params: {gs.best_params_}')
    print(f'[{model_name}] CV MSE: {-gs.best_score_:.4f}')
    
    return gs

# ----------------- Main Train/Test -----------------
def train_xgb(df, feature_cols, target_col="forecast_kw", train_frac=0.8):
    df = df.copy()
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[target_col], errors="coerce")

    valid = ~(X.isna().any(axis=1) | y.isna())
    X = X.loc[valid].to_numpy()
    y = y.loc[valid].to_numpy()
    timestamps = pd.to_datetime(df.loc[valid].index)

    n = len(y)
    n_train = int(train_frac * n)

    X_train, y_train = X[:n_train], y[:n_train]
    X_test,  y_test  = X[n_train:], y[n_train:]
    t_train, t_test  = timestamps[:n_train], timestamps[n_train:]

    print(f"x train: {X_train.shape} | y train: {y_train.shape}")
    print(f"x test : {X_test.shape}  | y test : {y_test.shape}")

    # Base model + param grid
    base = xgb.XGBRegressor(
        objective='reg:squarederror',
        tree_method='hist',
        random_state=42
    )
    param_grid = {
        'learning_rate': [0.1, 0.05, 0.01],
        'n_estimators':  [300, 600, 1000],
        'subsample':     [0.4, 0.6, 0.8],
        'max_depth':     [4, 6, 8]
    }

    xgb_tuned = model_validate(base, param_grid, X_train, y_train, model_name='XGBR', k_folds=5)
    xgb_model = xgb_tuned.best_estimator_

    # Test evaluation
    y_test_pred = xgb_model.predict(X_test)
    regression_metrics(y_test, y_test_pred, prefix="TEST")

    # Feature importances
    feature_importances = pd.Series(
        xgb_model.feature_importances_,
        index=feature_cols
    ).sort_values(ascending=False)
    print("\nFeature importances:\n", feature_importances)

    # Plots
    plt.figure(figsize=(7,6))
    plt.scatter(y_test, y_test_pred, s=10, alpha=0.6)
    lim = [min(y_test.min(), y_test_pred.min()), max(y_test.max(), y_test_pred.max())]
    plt.plot(lim, lim, "r--", linewidth=1)
    plt.title("TEST: True vs Predicted")
    plt.xlabel("True Power (kW)"); plt.ylabel("Predicted Power (kW)")
    plt.tight_layout(); plt.show()

    plt.figure(figsize=(11,4))
    plt.plot(t_test, y_test, label="True", linewidth=1)
    plt.plot(t_test, y_test_pred, label="Pred", linewidth=1)
    plt.title("TEST: Power time series")
    plt.legend(); plt.tight_layout(); plt.show()

    return xgb_model, feature_importances