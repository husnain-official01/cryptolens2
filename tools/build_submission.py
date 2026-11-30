"""One command: live analysis -> report PDF -> slides PPTX (all in the output folder).

    python tools/build_submission.py --symbol BTCUSDT --interval 1h
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis, make_report, make_slides  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Build the CryptoLens report and slides from LIVE Binance data")
    ap.add_argument("--symbol", default="BTCUSDT", choices=["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "LTCUSDT"])
    ap.add_argument("--interval", default="1h", choices=["15m", "30m", "1h", "4h", "1d"])
    ap.add_argument("--candles", type=int, default=3000)
    ap.add_argument("--outdir", default="submission")
    ap.add_argument("--no-pairs", action="store_true", help="skip the 7-pair comparison table (faster)")
    a = ap.parse_args()
    analysis.run_analysis(a.symbol, a.interval, a.outdir, a.candles, include_pairs=not a.no_pairs)
    print("Report :", make_report.build(a.outdir))
    print("Slides :", make_slides.build(a.outdir))


if __name__ == "__main__":
    main()
