"""Acquisition de données réelles de contexte marché (indices, VIX, pairs sectoriels et résultats AAPL)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.data_acquisition import DEFAULT_PERIOD, _fetch_via_yahoo_chart_api

CONTEXT_ASSETS = {
    "SPY": {"name": "SPDR S&P 500 ETF Trust", "type": "BenchmarkIndex", "sector": "Broad Market", "market": "NYSE Arca"},
    "QQQ": {"name": "Invesco QQQ Trust (NASDAQ-100)", "type": "BenchmarkIndex", "sector": "Technology/Growth", "market": "NASDAQ"},
    "^VIX": {"name": "CBOE Volatility Index", "type": "VolatilityIndex", "sector": "Macro", "market": "CBOE"},
    "MSFT": {"name": "Microsoft Corporation", "type": "PeerCompany", "sector": "Technology", "market": "NASDAQ"},
    "NVDA": {"name": "NVIDIA Corporation", "type": "PeerCompany", "sector": "Technology", "market": "NASDAQ"},
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_market_context(
    data_dir: Path = Path("data"),
    period: str = DEFAULT_PERIOD,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Télécharge les séries réelles SPY, QQQ, ^VIX, MSFT, NVDA et les dates de résultats AAPL."""
    data_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    asset_meta = {}

    for symbol, info in CONTEXT_ASSETS.items():
        df_sym, currency = _fetch_via_yahoo_chart_api(symbol, period=period)
        df_sym = df_sym.sort_values("Date").reset_index(drop=True)
        df_sym["Ticker"] = symbol
        df_sym["Return"] = df_sym["Close"].pct_change()
        df_sym["Volatility_20"] = df_sym["Return"].rolling(20, min_periods=20).std(ddof=1)
        frames.append(df_sym)
        asset_meta[symbol] = {
            **info,
            "currency": currency,
            "rows": int(len(df_sym)),
            "start_date": str(df_sym["Date"].iloc[0]),
            "end_date": str(df_sym["Date"].iloc[-1]),
        }

    df_context = pd.concat(frames, ignore_index=True)
    context_csv = data_dir / "market_context_real.csv"
    df_context.to_csv(context_csv, index=False, float_format="%.6f")

    # Calendrier réel des résultats trimestriels d'Apple Inc. (AAPL)
    earnings_rows = []
    try:
        ed = yf.Ticker("AAPL").get_earnings_dates(limit=60)
        if ed is not None and not ed.empty:
            ed_reset = ed.reset_index()
            dt_col = ed_reset.columns[0]
            ed_reset["Date"] = pd.to_datetime(ed_reset[dt_col], utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
            for _, r in ed_reset.iterrows():
                eps_est = None if pd.isna(r.get("EPS Estimate")) else float(r["EPS Estimate"])
                eps_rep = None if pd.isna(r.get("Reported EPS")) else float(r["Reported EPS"])
                surp = None if pd.isna(r.get("Surprise(%)")) else float(r["Surprise(%)"])
                earnings_rows.append(
                    {
                        "Date": str(r["Date"]),
                        "EPS_Estimate": eps_est,
                        "Reported_EPS": eps_rep,
                        "Surprise_Pct": surp,
                    }
                )
    except Exception:
        pass

    df_earnings = pd.DataFrame(earnings_rows).drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    earnings_csv = data_dir / "aapl_earnings_real.csv"
    df_earnings.to_csv(earnings_csv, index=False, float_format="%.4f")

    meta_out = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Yahoo Finance (Chart API v8 & yfinance earnings_dates)",
        "assets": asset_meta,
        "earnings_rows": int(len(df_earnings)),
        "context_csv_sha256": _sha256_file(context_csv),
        "earnings_csv_sha256": _sha256_file(earnings_csv),
    }
    (data_dir / "market_context_metadata.json").write_text(
        json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return df_context, df_earnings, meta_out


if __name__ == "__main__":
    ctx, earn, meta = fetch_market_context()
    print(f"Contexte marché réel sauvegardé : {len(ctx)} lignes ({len(CONTEXT_ASSETS)} actifs)")
    print(f"Calendrier résultats AAPL : {len(earn)} dates")
    print(earn.dropna().tail(8).to_string(index=False))
