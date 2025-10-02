import os
from typing import Iterable, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
try:
    import seaborn as sns # optional
    HAS_SEABORN = True
except Exception:
    HAS_SEABORN = False

def ensure_dt_index(df: pd.DataFrame, timestamp_col: Optional[str]) -> pd.DataFrame:
    """
    If timestamp_col -> transform to DatetimeIndex (without sort).
    If it is already DatetimeIndex -> keep it as it is.
    If there is no timestamp_col -> don't make any index changes.
    """
    out = df.copy()
    if timestamp_col and (timestamp_col in out.columns):
        out[timestamp_col] = pd.to_datetime(out[timestamp_col], errors="coerce")
        out = out.dropna(subset=[timestamp_col]).set_index(timestamp_col)
    return out

def explore_scada(
    df: pd.DataFrame,
    *,
    timestamp_col: Optional[str] = None,     # π.χ. "timestamp" ή None αν έχεις ήδη DatetimeIndex
    time_index: bool = True,                 # αν True και υπάρχει timestamp_col -> set_index
    plot_sample: int = 5000,                 # max points για γρήγορα plots
    correlation_threshold: float = 0.95,
    output_dir: str = "eda_outputs",
    numeric_cols: Optional[Iterable[str]] = None,  # αν θες να περιορίσεις ποιες numeric στήλες μπαίνουν σε plots/corr
    do_sort: bool = False                    # αν θέλεις ρητά sort στο χρόνο (default: False)
):
    """
    General-purpose PV/SCADA EDA.
    Επιστρέφει dict με correlation_matrix & redundant_pairs.
    """
    df = df.copy()
    os.makedirs(output_dir, exist_ok=True)

    print("Dataset Overview")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    # Dtypes & NaNs
    print("\nDtypes & Missing:")
    print(df.dtypes)
    na = df.isna().sum()
    print("\nNA>0:\n", na[na > 0] if (na > 0).any() else "none")

    # Χειρισμός χρόνου
    if time_index:
        df = ensure_dt_index(df, timestamp_col)
        if do_sort and isinstance(df.index, pd.DatetimeIndex):
            df = df.sort_index()
    print("\nIndex type:", type(df.index))
    if isinstance(df.index, pd.DatetimeIndex):
        print("Time Range:", df.index.min(), "→", df.index.max())
        print("Duplicate timestamps:", int(df.index.duplicated().sum()))

    # Numeric subset 
    if numeric_cols is not None:
        numeric_cols = [c for c in numeric_cols if c in df.columns]
        df_numeric = df[numeric_cols].select_dtypes(include=[np.number])  
    else:
        df_numeric = df.select_dtypes(include=[np.number])

    # Time series preview (numeric)
    if not df_numeric.empty:
        print("\nPlotting Time Series (numeric preview)...")
        # δείξε μέχρι plot_sample γραμμές (για απόδοση)
        preview = df_numeric.iloc[:plot_sample]
        # πολλά subplots -> βάλε όριο για να μη γίνει τεράστιο
        ncols = min(len(preview.columns), 12)
        preview.iloc[:, :ncols].plot(subplots=True, figsize=(15, min(3 * ncols, 24)))
        plt.suptitle("SCADA Time Series Preview", fontsize=14)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/time_series_preview.png", dpi=300, bbox_inches="tight")
        plt.show()
    else:
        print("\n[skip] No numeric columns for time series.")

    # Histograms
    if not df_numeric.empty:
        print("Plotting Histograms...")
        # κάνε 2–3 batches αν έχεις πολλές στήλες
        cols = list(df_numeric.columns)
        step = 12
        for i in range(0, len(cols), step):
            chunk = cols[i:i + step]
            df_numeric[chunk].hist(bins=30, figsize=(15, 8))
            plt.suptitle(f"Histograms ({i+1}–{i+len(chunk)})", fontsize=14)
            plt.tight_layout()
            plt.savefig(f"{output_dir}/histograms_{i+1}_{i+len(chunk)}.png", dpi=300, bbox_inches="tight")
            plt.show()
    else:
        print("[skip] No numeric columns for histograms.")

    # Boxplots
    if not df_numeric.empty:
        print("Plotting Boxplots...")
        cols = list(df_numeric.columns)
        step = 12
        for i in range(0, len(cols), step):
            chunk = cols[i:i + step]
            df_numeric[chunk].plot(kind="box", subplots=True, layout=(min(4, len(chunk)), -1), figsize=(15, 8))
            plt.suptitle(f"Boxplots ({i+1}–{i+len(chunk)})", fontsize=14)
            plt.tight_layout()
            plt.savefig(f"{output_dir}/boxplots_{i+1}_{i+len(chunk)}.png", dpi=300, bbox_inches="tight")
            plt.show()
    else:
        print("[skip] No numeric columns for boxplots.")

    # Correlation matrix
    corr = pd.DataFrame()
    if not df_numeric.empty:
        print("Computing correlation matrix...")
        corr = df_numeric.corr(numeric_only=True)

        plt.figure(figsize=(min(12, 1.2 * len(corr)), min(10, 1.0 * len(corr))))
        if HAS_SEABORN and (len(corr) <= 40):  # seaborn αν υπάρχει & όχι τεράστιο
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=False)
        else:
            im = plt.imshow(corr.values, aspect="auto")
            plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
            plt.yticks(range(len(corr.index)), corr.index)
            plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.title("Correlation Matrix", fontsize=14)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/correlation_matrix.png", dpi=300, bbox_inches="tight")
        plt.show()
    else:
        print("[skip] No numeric columns for correlation.")

    # Highly correlated pairs (redundancy)
    def find_redundant_features(corr_matrix: pd.DataFrame, threshold: float):
        if corr_matrix.empty:
            return pd.Series(dtype=float)
        corr_pairs = corr_matrix.abs().unstack().sort_values(ascending=False)
        corr_pairs = corr_pairs[corr_pairs < 1.0]  # remove self-pairs
        redundant = corr_pairs[corr_pairs > threshold].drop_duplicates()
        return redundant

    redundant_pairs = find_redundant_features(corr, threshold=correlation_threshold)

    print(f"\nHighly Correlated Feature Pairs (|r| > {correlation_threshold}):")
    if isinstance(redundant_pairs, pd.Series) and redundant_pairs.empty:
        print("No strongly redundant pairs detected.")
    else:
        print(redundant_pairs)

    # Save CSV outputs
    if not corr.empty:
        corr.to_csv(f"{output_dir}/correlation_matrix.csv")
    if isinstance(redundant_pairs, pd.Series) and not redundant_pairs.empty:
        redundant_pairs.to_csv(f"{output_dir}/highly_correlated_features.csv")

    print(f"\nEDA results saved in: {output_dir}/")

    return {
        "correlation_matrix": corr,
        "redundant_pairs": redundant_pairs
    }


def explore_and_save(
    df: pd.DataFrame,
    *,
    output_dir: str = "eda_outputs",
    correlation_threshold: float = 0.95,
    timestamp_col: Optional[str] = None,
    numeric_cols: Optional[Iterable[str]] = None
):
    """
    Thin wrapper. Χρησιμοποιεί explore_scada και αποθηκεύει ήδη τα PNG/CSV.
    """
    os.makedirs(output_dir, exist_ok=True)
    return explore_scada(
        df,
        timestamp_col=timestamp_col,
        time_index=True,
        plot_sample=5000,
        correlation_threshold=correlation_threshold,
        output_dir=output_dir,
        numeric_cols=numeric_cols,
    )

