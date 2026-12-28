"""
Resample OHLCV dari timeframe yang lebih kecil ke yang lebih besar.
Contoh: 1 menit -> 5 menit (M5), konsisten dengan MT5 TIMEFRAME_M5.
"""

from __future__ import annotations

from collections import OrderedDict

import pandas as pd


def resample_ohlcv(
    df: pd.DataFrame,
    freq: str = "5min",
    label: str = "left",
    closed: str = "left",
) -> pd.DataFrame:
    """
    Resample DataFrame OHLCV ke frekuensi yang lebih rendah.

    Parameter
    ----------
    df : pd.DataFrame
        Index harus DatetimeIndex. Kolom: open, high, low, close, [tick_volume].
    freq : str
        Pandas offset string, mis. "5min", "1H", "1D".
    label, closed : str
        Parameter resample pandas.

    Returns
    -------
    pd.DataFrame
        OHLCV yang telah di-resample, dropna pada OHLC.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Index harus DatetimeIndex untuk resample.")

    agg = OrderedDict([
        ("open", "first"),
        ("high", "max"),
        ("low", "min"),
        ("close", "last"),
    ])
    if "tick_volume" in df.columns:
        agg["tick_volume"] = "sum"
    elif "volume" in df.columns:
        agg["volume"] = "sum"

    out = df.resample(freq, label=label, closed=closed).agg(agg)
    out = out.dropna(subset=["open", "high", "low", "close"])
    return out