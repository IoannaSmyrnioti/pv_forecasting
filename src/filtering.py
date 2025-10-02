import numpy as np
import pandas as pd

def _pick_first(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    " Return the first column name from candidates that exists in df, or None."
    for c in candidates:
        if c in df.columns:
            return c
    return None

def filter_pv_data(
    df: pd.DataFrame,
    *,
    power_key: str = "power_kw",
    # GTI/POA (plane-of-array proxies) > GHI
    irr_candidates: tuple[str, ...] = ("gti_wm2","poa_wm2","ghi_wm2"),
    solar_elev_key: str | None = "solar_apparent_elevation_degrees",
    solar_dir_z_key: str | None = "solar_apparent_direction_z_unitless",
    # night rule
    night_irr_threshold: float = 10.0,     # W/m² (αν δεν έχεις solar elevation)
    use_solar_elev_for_night: bool = True,
    use_solar_elev_for_irr_bounds: bool = True, # χρηση αν δεν έχεις κατεύθυνση ηλίου z   
    # physics-based prefilters
    irr_upper_bounds: dict | None = None,  # π.χ. {"gti_wm2":1500,"poa_wm2":1500,"ghi_wm2":1200,"dni_wm2":1100}
    capacity_kw: float | None = None,      # plant nominal (AC ή DC ανά ορισμό σου)
    capacity_tol: float = 0.02,            # 2% headroom

    # PR sanity (αν έχεις capacity + irradiance)
    pr_bounds: tuple[float,float] | None = (0.05, 1.2),
    irr_min_for_pr: float = 50.0,          # W/m² κατώφλι για PR
    # return mode
    keep: str = "kept",                    # "kept" | "removed" | "all"
    include_flags: bool = False,
    verbose: bool = True

):
    """
    Simple pv filtering :
    - f_night_nonzero: night (z<=0 or elev<=0 or irr<threshold) & power>tiny
    - f_over_capacity: power > capacity_kw * (1 + capacity_tol)
    - f_irr_out_of_range: any irradiance column > specified upper bound
    - f_pr_out_of_bounds: PR not in [lo,hi] when irr >= irr_min_for_pr

    """
    out = df.copy()
    n0 = len(out)
    irr_key = _pick_first(out, irr_candidates)

    # numeric views
    pw = pd.to_numeric(out[power_key], errors="coerce") if power_key in out.columns else pd.Series(np.nan, index=out.index)
    irr = pd.to_numeric(out[irr_key], errors="coerce") if irr_key is not None else pd.Series(np.nan, index=out.index)
    elev = (pd.to_numeric(out[solar_elev_key], errors="coerce")
            if (solar_elev_key and solar_elev_key in out.columns) else pd.Series(np.nan, index=out.index))
    zhat = (pd.to_numeric(out[solar_dir_z_key], errors="coerce")
            if (solar_dir_z_key and solar_dir_z_key in out.columns) else pd.Series(np.nan, index=out.index))
    
    # init flags
    out["f_night_nonzero"]     = False
    out["f_over_capacity"]     = False
    out["f_irr_out_of_range"]  = False
    out["f_pr_out_of_bounds"]  = False

    # irradiance upper bounds per channel (αν δοθούν)
    if irr_upper_bounds:
        irr_out = pd.Series(False, index=out.index)
        for col, ub in irr_upper_bounds.items():
            if col in out.columns:
                iv = pd.to_numeric(out[col], errors="coerce")
                irr_out |= (iv > float(ub))
        out["f_irr_out_of_range"] = irr_out

    # night rule
    night_mask = pd.Series(False, index=out.index)
    if solar_dir_z_key and (solar_dir_z_key in out.columns):
        night_mask |= (zhat <= 0.0)
    elif use_solar_elev_for_night and solar_elev_key and (solar_elev_key in out.columns):
        night_mask |= (elev <= 0.0)
    elif irr_key is not None:
        night_mask |= (irr < float(night_irr_threshold))

    tiny_kw = 1e-3
    out["f_night_nonzero"] = night_mask & (pw > tiny_kw)

    # capacity rule
    if (capacity_kw is not None) and np.isfinite(capacity_kw) and (power_key in out.columns):
        out["f_over_capacity"] = pw > (float(capacity_kw) * (1.0 + float(capacity_tol)))

    # PR sanity
    if (pr_bounds is not None) and (capacity_kw is not None) and (irr_key is not None) and (power_key in out.columns):
        irr_clip = irr.clip(lower=0)
        mask_pr = irr_clip >= float(irr_min_for_pr)
        denom = (irr_clip/1000.0) * float(capacity_kw)
        pr = pd.Series(np.nan, index=out.index)
        ok = mask_pr & (denom > 0)
        pr.loc[ok] = pw.loc[ok] / denom.loc[ok]
        lo, hi = pr_bounds
        pr_flag = pd.Series(False, index=out.index)
        pr_flag.loc[ok] = ~pr.loc[ok].between(lo, hi)
        out["f_pr_out_of_bounds"] = pr_flag

    # τελική απόφαση
    flag_cols = ["f_night_nonzero","f_over_capacity","f_irr_out_of_range","f_pr_out_of_bounds"]
    out["prefilter_remove"] = out[flag_cols].any(axis=1)

    kept_mask = ~out["prefilter_remove"]
    kept = int(kept_mask.sum())
    removed = n0 - kept

    mode = keep.lower()
    if mode == "kept":
        result = out.loc[kept_mask].copy()
    elif mode == "removed":
        result = out.loc[~kept_mask].copy()
    elif mode == "all":
        result = out.copy()
    else:
        raise ValueError("keep must be one of: 'kept','removed','all'")

    if not include_flags:
        result = result.drop(columns=flag_cols+["prefilter_remove"], errors="ignore")

    summary = {
        "rows_before": n0,
        "rows_kept": kept,
        "rows_removed": removed,
        "pct_removed": 0 if n0 == 0 else 100*removed/n0,
        "irr_key_used": irr_key,
        "night_rule": ("z>0" if solar_dir_z_key and (solar_dir_z_key in df.columns)
                       else ("elev>0" if use_solar_elev_for_night and solar_elev_key and (solar_elev_key in df.columns)
                             else f"{irr_key} ≥ {night_irr_threshold} W/m²" if irr_key else "none")),
        "irr_upper_bounds": irr_upper_bounds,
        "capacity_kw": capacity_kw,
        "capacity_tol": capacity_tol,
        "pr_bounds": pr_bounds,
        "irr_min_for_pr": irr_min_for_pr,
        "flag_rates": {c: float(out[c].mean()) for c in flag_cols},
        "return_mode": mode,
        "include_flags": bool(include_flags),
    }
    if verbose:
        print("[PV FILTER] summary:", summary)
    return result, summary
