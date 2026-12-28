"""Unit tests untuk modul data."""

import pandas as pd
import pytest

from src.data.validator import DataValidator, quick_validate
from src.data.resample import resample_ohlcv


def test_validator_good_data():
    df = pd.DataFrame({
        "open": [100.0, 101.0, 102.0],
        "high": [101.0, 102.0, 103.0],
        "low": [99.0, 100.0, 101.0],
        "close": [100.5, 101.5, 102.5],
    }, index=pd.date_range("2024-01-01", periods=3, freq="5min"))
    result = quick_validate(df)
    assert result.is_valid is True
    assert len(result.errors) == 0


def test_validator_bad_ohlc():
    df = pd.DataFrame({
        "open": [100.0],
        "high": [90.0],   # high < low -> invalid
        "low": [95.0],
        "close": [100.0],
    }, index=pd.date_range("2024-01-01", periods=1, freq="5min"))
    result = quick_validate(df)
    assert result.is_valid is False
    assert any("high < low" in e for e in result.errors)


def test_resample():
    idx = pd.date_range("2024-01-01", periods=12, freq="1min")
    df = pd.DataFrame({
        "open": [100.0 + i for i in range(12)],
        "high": [101.0 + i for i in range(12)],
        "low": [99.0 + i for i in range(12)],
        "close": [100.0 + i for i in range(12)],
        "tick_volume": [10] * 12,
    }, index=idx)
    out = resample_ohlcv(df, freq="5min")
    assert len(out) == 3  # 12 bar 1menit -> 3 bar 5menit (kelompok terakhir 2 bar tetap valid)