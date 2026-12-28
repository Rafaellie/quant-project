"""
Validator kualitas data OHLCV.
Deteksi masalah umum yang bisa merusak backtest / training:
  - Gap waktu yang besar
  - OHLC relations yang salah (high < low, close di luar range, dll)
  - Nilai nol / negatif pada harga
  - Outlier ekstrem
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd


@dataclass
class ValidationResult:
    is_valid: bool
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)
        self.is_valid = False


class DataValidator:
    def __init__(
        self,
        max_gap_minutes: int = 60,
        max_return_zscore: float = 10.0,
        allow_negative: bool = False,
    ):
        self.max_gap_minutes = max_gap_minutes
        self.max_return_zscore = max_return_zscore
        self.allow_negative = allow_negative

    def validate(self, df: pd.DataFrame) -> ValidationResult:
        result = ValidationResult(is_valid=True)

        if df.empty:
            result.add_error("DataFrame kosong.")
            return result

        # 1. Cek harga nol / negatif
        price_cols = ["open", "high", "low", "close"]
        for col in price_cols:
            if col in df.columns:
                if (df[col] <= 0).any():
                    n = int((df[col] <= 0).sum())
                    result.add_error(f"{n} bar memiliki {col} <= 0 (harga tidak valid).")
                if not self.allow_negative and (df[col] < 0).any():
                    result.add_error(f"{col} mengandung nilai negatif.")

        # 2. Cek relasi OHLC: high >= low, high >= open/close, low <= open/close
        if all(c in df.columns for c in price_cols):
            bad_high = (df["high"] < df["low"]).sum()
            if bad_high > 0:
                result.add_error(f"{int(bad_high)} bar: high < low.")
            bad_open = (df["open"] > df["high"]) | (df["open"] < df["low"])
            if bad_open.any():
                result.add_error(f"{int(bad_open.sum())} bar: open di luar range [low, high].")
            bad_close = (df["close"] > df["high"]) | (df["close"] < df["low"])
            if bad_close.any():
                result.add_error(f"{int(bad_close.sum())} bar: close di luar range [low, high].")

        # 3. Cek gap waktu besar
        if isinstance(df.index, pd.DatetimeIndex) and len(df) > 1:
            diffs = df.index.to_series().diff().dropna()
            median_gap = diffs.median()
            big_gaps = diffs > pd.Timedelta(minutes=self.max_gap_minutes)
            if big_gaps.any():
                n_big = int(big_gaps.sum())
                max_gap = diffs[big_gaps].max()
                result.add_warning(
                    f"{n_big} gap waktu > {self.max_gap_minutes} menit. "
                    f"Gap terbesar: {max_gap}."
                )

        # 4. Cek outlier return (z-score)
        if "close" in df.columns and len(df) > 30:
            rets = df["close"].pct_change().dropna()
            if rets.std() > 0:
                z = (rets - rets.mean()) / rets.std()
                n_out = int((z.abs() > self.max_return_zscore).sum())
                if n_out > 0:
                    result.add_warning(
                        f"{n_out} return outlier (|z| > {self.max_return_zscore})."
                    )

        return result


def quick_validate(df: pd.DataFrame) -> ValidationResult:
    return DataValidator().validate(df)