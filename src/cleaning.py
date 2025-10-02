import pandas as pd
import numpy as np

def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    # optional: normalize column labels to avoid hidden spaces / case mismatches
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace(r"\s+", "_", regex=True)
    )
    return df

def prepare_col_map(df_cols: list[str], col_map: dict | None) -> dict:
    """
    Ensure col_map is in the correct direction for pandas.rename:
    {existing_name -> new_standard_name}.
    If the user passed {standard -> existing}, flip it.
    """
    if not col_map:
        return {}

    df_set = set(df_cols)
    keys_in_df = [k in df_set for k in col_map.keys()]
    vals_in_df = [v in df_set for v in col_map.values()]

    if any(keys_in_df) and not any(vals_in_df):
        # Looks correct already: keys match df columns
        return col_map
    if any(vals_in_df) and not any(keys_in_df):
        # Looks reversed: values match df columns, flip it
        return {v: k for k, v in col_map.items()}

    # Ambiguous or neither matches; be explicit about the problem
    raise ValueError(
        "col_map does not match your DataFrame columns. "
        "Pass mapping as {existing_df_name: standard_name}. "
        f"DataFrame columns: {sorted(df_cols)} | col_map: {col_map}"
    )

def log_step(step_name: str, before: int, after: int, steps_list: list, initial_total: int):
    """Log step name, dropped count, and percentages."""
    dropped = before - after
    pct_prev = round(100 * dropped / before, 2) if before else 0.0
    pct_orig = round(100 * dropped / initial_total, 2) if initial_total else 0.0
    steps_list.append((step_name, dropped, pct_prev, pct_orig))

def clean_scada_data(
    df: pd.DataFrame,
    *,
    # schema awareness (prefer {existing_df_name: standard_name})
    col_map: dict | None = None,
    timestamp_key: str = "timestamp",
    power_key: str = "power_kw",
    # behavior
    features_to_keep: list[str] | None = None,
    dropna: bool = True,
    drop_duplicates: bool = True,
    enforce_nonnegative_power: bool = True,
    irradiance_floor_cols: tuple[str, ...] = ("gti_wm2","poa_wm2","ghi_wm2","dni_wm2","dhi_wm2"),
    availability_keys: tuple[str, ...] = ("availability_bool","data_availability"),
    verbose: bool = True,
):
    """
    Basic SCADA cleaning pipeline.
    - rename columns for schema consistency (if col_map provided)
    - keep only requested features (if features_to_keep provided)
    - drop rows where data_availability is 0 (if column exists)
    - clip obvious ranges (e.g. power_setpoint >= 0)
    - drop NaNs early (if dropna=True)
    - drop duplicate timestamps (if drop_duplicates=True)
    - enforce power >= 0 (if enforce_nonnegative_power=True)
    - enforce irradiance >= 0 for specified columns (if irradiance_floor_cols provided)
    - final NaN sweep (if dropna=True) 
    Returns (clean_df, report_dict).
    """
    dfc = normalize_cols(df)
    n0 = len(dfc)
    steps = []

    # 0) Optional rename for schema consistency
    if col_map:
        rename_map = prepare_col_map(dfc.columns.tolist(), col_map)
        dfc = dfc.rename(columns=rename_map)
    
    # 0.5) Keep only requested features
    if features_to_keep:
        missing = [c for c in features_to_keep if c not in dfc.columns]
        if missing:
            raise KeyError(f"Missing required columns: {missing}")
        dfc = dfc[features_to_keep]

    # 1) Drop rows where data_availability is 0
    avail_col = next((k for k in availability_keys if k in dfc.columns), None)
    if avail_col is not None:
        before = len(dfc)
        mask = pd.to_numeric(dfc[avail_col], errors="coerce").fillna(0) != 0
        dfc = dfc[mask]
        log_step("drop_unavailable", before, len(dfc), steps, n0)
    
    # 2) Drop NaNs early
    if dropna:
        before = len(dfc)
        dfc = dfc.dropna()
        log_step("dropna_initial", before, len(dfc), steps, n0)

    # 3) Drop duplicate timestamps
    if drop_duplicates and (timestamp_key in dfc.columns):
        before = len(dfc)
        if timestamp_key in dfc.columns:
            dfc = dfc.drop_duplicates(subset=[timestamp_key])
        elif isinstance(dfc.index, pd.DatetimeIndex):
            dfc = dfc[~dfc.index.duplicated(keep="first")]
        log_step("duplicate_timestamps", before, len(dfc), steps, n0)

    # 4) PV-optional: power_setpoint >= 0
    if "power_setpoint" in dfc.columns:
        dfc["power_setpoint"] = dfc["power_setpoint"].clip(lower=0)

    # 5) power >= 0 (ασφαλές σε PV)
    if enforce_nonnegative_power and (power_key in dfc.columns):
        before = len(dfc)
        dfc = dfc[pd.to_numeric(dfc[power_key], errors="coerce") >= 0.0]
        log_step("power_ge_0", before, len(dfc), steps, n0)
    
    # 6) irradiance floors (μόνο κάτω όριο -> hygiene, όχι physics cap)
    if irradiance_floor_cols:
        before = len(dfc)
        for c in irradiance_floor_cols:
            if c in dfc.columns:
                dfc[c] = pd.to_numeric(dfc[c], errors="coerce").clip(lower=0) 
        log_step("irr_ge_0_for_defined_cols", before, len(dfc), steps, n0)

    # 7) Final NaN sweep
    before = len(dfc)
    dfc = dfc.dropna()
    log_step("dropna_final", before, len(dfc), steps, n0)

    # Report
    report = {
        "initial_rows": n0,
        "final_rows": len(dfc),
        "removed_rows": n0 - len(dfc),
        "removed_pct": ((n0 - len(dfc)) / n0) * 100 if n0 else 0,
        "steps": steps,
        "params": {
            "features_kept": features_to_keep,
            "timestamp_key": timestamp_key,
            "power_key": power_key,
            "irradiance_floor_cols": irradiance_floor_cols,
            "availability_keys": availability_keys,
            "dropna": dropna,
            "col_map": col_map,
            
        },
    }

    if verbose:
        print("\nClean report:")
        print(report)

    return dfc, report

