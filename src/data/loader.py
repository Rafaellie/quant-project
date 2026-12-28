"""
Loader data OHLCV dari CSV.
Memastikan:
  - Index datetime yang di-parse dengan benar
  - Tidak ada duplikasi timestamp
  - Urutan kronologis
  - Kolom standar: open, high, low, close, volume/tick_volume
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd


@dataclass
class OHLCVFrame:
    """Wadah data OHLCV dengan metadata."""
    df: pd.DataFrame
    symbol: str
    timeframe: str
    source_path: str
    n_bars: int
    start_ts: pd.Timestamp
    end_ts: pd.Timestamp


class OHLCVLoader:
    REQUIRED_COLS = {"open", "high", "low", "close"}
    VOLUME_ALIASES = {"volume", "tick_volume", "vol"}

    def __init__(self, symbol: str = "XAUUSD", timeframe: str = "M5"):
        self.symbol = symbol
        self.timeframe = timeframe

    def load_csv(
        self,
        path: str | Path,
        date_column: str = "Date",
        volume_column: str | None = None,
        nrows: int | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> OHLCVFrame:
        """
        Baca CSV OHLCV, normalisasi kolom, validasi, dan kembalikan OHLCVFrame.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Data tidak ditemukan: {path}")

        df = pd.read_csv(path, nrows=nrows, parse_dates=[date_column], index_col=date_column)
        df.columns = [c.strip().lower() for c in df.columns]

        # Normalisasi nama volume
        if volume_column:
            df = df.rename(columns={volume_column.lower(): "tick_volume"})
        else:
            for alias in self.VOLUME_ALIASES:
                if alias in df.columns:
                    df = df.rename(columns={alias: "tick_volume"})
                    break

        missing = self.REQUIRED_COLS - set(df.columns)
        if missing:
            raise ValueError(f"Kolom wajib hilang: {missing}")

        # Pilih kolom standar
        keep = ["open", "high", "low", "close"]
        if "tick_volume" in df.columns:
            keep.append("tick_volume")
        df = df[keep].astype("float64")

        # Hapus duplikasi index, urutkan
        df = df[~df.index.duplicated(keep="last")].sort_index()

        # Filter tanggal jika diperlukan
        if start:
            df = df[df.index >= pd.Timestamp(start)]
        if end:
            df = df[df.index < pd.Timestamp(end)]

        if df.empty:
            raise ValueError(f"Data kosong setelah filter: {path}")

        return OHLCVFrame(
            df=df,
            symbol=self.symbol,
            timeframe=self.timeframe,
            source_path=str(path),
            n_bars=len(df),
            start_ts=df.index.min(),
            end_ts=df.index.max(),
        )


def load_ohlcv(
    path: str | Path,
    symbol: str = "XAUUSD",
    timeframe: str = "M5",
    **kwargs,
) -> OHLCVFrame:
    loader = OHLCVLoader(symbol=symbol, timeframe=timeframe)
    return loader.load_csv(path, **kwargs)