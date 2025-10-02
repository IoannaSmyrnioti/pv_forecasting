# src/io_utils.py
import pandas as pd

def load_station_data(station: str, base_path: str = "data/") -> pd.DataFrame:
    """
    Load power and weather data for a given station and merge on timestamp.

    Parameters
    ----------
    station : str
        Station name (e.g., 'saw' or 'erw').
    base_path : str
        Path where CSVs are stored.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame with aligned power and weather data.
    """
    power_path = f"{base_path}/{station}_dummy_power_data.csv"
    weather_path = f"{base_path}/{station}_weather_data.csv"

    # Read
    power_data = pd.read_csv(power_path, parse_dates=["timestamp"], index_col="timestamp")
    weather_data = pd.read_csv(weather_path, parse_dates=["timestamp"], index_col="timestamp")

    # Check index alignment
    if not power_data.index.equals(weather_data.index):
        raise ValueError(f"[{station}] Indices of power and weather data do not match!")

    # Merge
    data = pd.concat([power_data, weather_data], axis=1)

    # NaN check
    if data.isna().any().any():
        raise ValueError(f"[{station}] Null values detected after merging power and weather data.")

    return data