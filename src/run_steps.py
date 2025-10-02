import os
import pandas as pd

from eda_tools import explore_and_save
from io_utils import load_station_data
from cleaning import clean_scada_data 
from filtering import filter_pv_data
from model_xgb import train_xgb

stations = ["saw", "erw"]

# 1) Μικρός χάρτης μετονομασίας μόνο για power
COL_MAP = {
    "forecast_kw": "power_kw",
}

FEATURES_TO_KEEP = [
    #"timestamp",
    "power_kw",
    "ghi_wm2", "dhi_wm2", "dni_wm2", "gti_wm2",
    "apparent_temperature_c", 
    "wind_speed_10m_ms", 
    "cloud_cover_percent", 
    "solar_apparent_direction_x_unitless", 
    "solar_apparent_direction_y_unitless", 
    "solar_apparent_direction_z_unitless",
    "availability_bool"
]

IRR_COLS = ("gti_wm2", "ghi_wm2", "dni_wm2", "dhi_wm2")

TARGET = "power_kw"

SAVE = False  # <--- βάλε True αν θες να αποθηκεύεις

for station in stations:
    print(f"\n==== {station} ====")

    # --- Load raw merged data (power+weather) ανά station
    df_raw = load_station_data(station, base_path="data")
    print(f"[{station}] raw shape: {df_raw.shape}")

    # 1) EDA (RAW) – DatetimeIndex, όλες οι numeric
    explore_and_save(
        df_raw,
        output_dir=f"outputs/eda_raw_{station}",
        correlation_threshold=0.85,
        timestamp_col=None,     # DatetimeIndex
        numeric_cols=None       # όλες οι αριθμητικές
    )

    # --- Cleaning (απλό & robust)
    clean_df, report = clean_scada_data(
        df_raw,
        col_map=COL_MAP,
        features_to_keep=FEATURES_TO_KEEP,
        power_key="power_kw",
        irradiance_floor_cols=IRR_COLS,
        availability_keys=("availability_bool", "data_availability"),
        dropna=True,
        drop_duplicates=True,
        enforce_nonnegative_power=True,
        verbose=True,
    )

    print(f"[{station}] cleaned shape: {clean_df.shape}")

    df_filt, filt_summary = filter_pv_data(
        clean_df,
        power_key="power_kw",
        irr_candidates=("gti_wm2","poa_wm2","ghi_wm2"),
        solar_elev_key="solar_apparent_elevation_degrees",
        solar_dir_z_key="solar_apparent_direction_z_unitless",
        night_irr_threshold=10.0,
        use_solar_elev_for_night=True,
        irr_upper_bounds={"gti_wm2":1500,"ghi_wm2":1200,"dni_wm2":1100},
        capacity_kw=None,
        capacity_tol=0.02,
        pr_bounds=(0.05,1.2),
        irr_min_for_pr=50.0,
        keep="kept",
        include_flags=False,
        verbose=True,
    )

    print(f"[{station}] filtered shape: {df_filt.shape}")

    if TARGET not in df_filt.columns:
        raise KeyError(f"[{station}] λείπει το target '{TARGET}'")
    
    feature_cols = [c for c in df_filt.columns if c != TARGET]
    
    print(f"\n=== {station} | using {len(feature_cols)} features ===")
    
    # Train + plots + feature importances (εκτυπώνονται)
    model, feat_imp = train_xgb(
        df_filt[[*feature_cols, TARGET]].copy(),
        feature_cols=feature_cols, 
        target_col=TARGET,
        train_frac=0.80,
    )

    print(f"\n[{station}] Top features:\n{feat_imp.head()}\n")

    if SAVE:
        from pathlib import Path
        OUT_DIR = Path("outputs")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "models").mkdir(exist_ok=True)
        (OUT_DIR / "reports").mkdir(exist_ok=True)

        model.save_model((OUT_DIR / "models" / f"xgb_{station}.json").as_posix())
        feat_imp.to_csv(OUT_DIR / "reports" / f"feature_importances_{station}.csv", index=True)
        pd.Series(filt_summary).to_json(OUT_DIR / "reports" / f"filter_summary_{station}.json")
        pd.Series(report).to_json(OUT_DIR / "reports" / f"clean_report_{station}.json")
        print(f"[{station}] Saved model & reports.")

