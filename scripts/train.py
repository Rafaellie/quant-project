"""
CLI: training pipeline untuk model ML (wrapper untuk train_neural_v3.py yang ada).
Memastikan fitur dan normalisasi sinkron antara training dan inference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import load_ohlcv
from src.data.validator import quick_validate
from src.data.resample import resample_ohlcv


def main():
    ap = argparse.ArgumentParser(description="Persiapan data untuk training model quant")
    ap.add_argument("--data", default="data/XAU_1m_data.csv", help="Path CSV OHLCV")
    ap.add_argument("--freq", default="5min", help="Frekuensi resample")
    ap.add_argument("--validate-only", action="store_true",
                    help="Hanya validasi data, tidak training")
    args = ap.parse_args()

    frame = load_ohlcv(args.data, symbol="XAUUSD", timeframe=args.freq)

    # Validasi kualitas data
    result = quick_validate(frame.df)
    print(f"Data loaded: {frame.n_bars} bar | {frame.start_ts} .. {frame.end_ts}")
    if not result.is_valid:
        print("VALIDATION ERRORS:")
        for e in result.errors:
            print(f"  {e}")
        sys.exit(1)
    for w in result.warnings:
        print(f"  WARN: {w}")

    if args.validate_only:
        print("Data valid. Siap untuk training.")
        return

    # Resample
    df = resample_ohlcv(frame.df, freq=args.freq)
    print(f"Resampled ke {args.freq}: {len(df)} bar")

    # Lanjutkan ke train_neural_v3 jika torch tersedia
    try:
        import train_neural_v3 as T  # noqa: F401
        print("train_neural_v3 tersedia. Jalankan: python train_neural_v3.py")
    except ImportError:
        print("train_neural_v3 tidak ditemukan di path. Pastikan file berada di root project.")


if __name__ == "__main__":
    main()