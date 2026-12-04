"""Couche 1 : Acquisition des données boursières réelles depuis Yahoo Finance."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

DEFAULT_TICKER = "AAPL"
DEFAULT_COMPANY_NAME = "Apple Inc."
DEFAULT_SECTOR = "Technology"
DEFAULT_MARKET = "NASDAQ"
DEFAULT_PERIOD = "7y"  # Garantit > 1525 séances pour conserver ~1500 après warm-up
DEFAULT_RAW_ROWS = 1525


@dataclass(frozen=True)
class DatasetMetadata:
    """Métadonnées traçables du jeu de données brut."""

    ticker: str
    company_name: str
    sector: str
    market: str
    source: str
    source_url: str
    currency: str
    price_adjustment: str
    downloaded_at_utc: str
    rows: int
    start_date: str
    end_date: str
    columns: list[str]
    sha256: str


def _normalize_yfinance_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Normalise les colonnes retournées par yfinance (Mono ou MultiIndex)."""
    if isinstance(df.columns, pd.MultiIndex):
        if ticker in df.columns.get_level_values(-1):
            df = df.xs(ticker, axis=1, level=-1)
        elif ticker in df.columns.get_level_values(0):
            df = df.xs(ticker, axis=1, level=0)
        else:
            df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

    df = df.reset_index()
    if "Datetime" in df.columns and "Date" not in df.columns:
        df = df.rename(columns={"Datetime": "Date"})

    expected = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans la réponse yfinance : {missing}")

    df = df[expected].copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d")
    for col in ["Open", "High", "Low", "Close"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
    df["Volume"] = pd.to_numeric(df["Volume"], errors="raise").astype("int64")
    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
    return df


def _fetch_via_yahoo_chart_api(ticker: str, period: str = DEFAULT_PERIOD) -> tuple[pd.DataFrame, str]:
    """Interroge directement l'API officielle Yahoo Finance Chart v8 (données réelles)."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {"range": period, "interval": "1d", "events": "div,splits"}
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, params=params, headers=headers, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    results = payload.get("chart", {}).get("result") or []
    if not results:
        raise RuntimeError(f"Réponse vide de Yahoo Finance Chart API pour {ticker}.")

    result = results[0]
    meta = result.get("meta", {})
    tz_name = meta.get("exchangeTimezoneName", "America/New_York")
    currency = str(meta.get("currency", "USD"))

    timestamps = result["timestamp"]
    quote = result["indicators"]["quote"][0]
    adjclose = result["indicators"]["adjclose"][0]["adjclose"]

    dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(tz_name).strftime("%Y-%m-%d")
    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": pd.Series(quote["open"], dtype="float64"),
            "High": pd.Series(quote["high"], dtype="float64"),
            "Low": pd.Series(quote["low"], dtype="float64"),
            "RawClose": pd.Series(quote["close"], dtype="float64"),
            "AdjClose": pd.Series(adjclose, dtype="float64"),
            "Volume": pd.Series(quote["volume"], dtype="float64"),
        }
    ).dropna()

    # Ajuster Open, High, Low par le même facteur splits/dividendes que AdjClose
    adj_factor = df["AdjClose"] / df["RawClose"]
    df["Open"] = df["Open"] * adj_factor
    df["High"] = df["High"] * adj_factor
    df["Low"] = df["Low"] * adj_factor
    df["Close"] = df["AdjClose"]
    df["Volume"] = df["Volume"].round().astype("int64")

    df = df[["Date", "Open", "High", "Low", "Close", "Volume"]]
    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
    return df, currency


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_real_stock_data(
    ticker: str = DEFAULT_TICKER,
    target_raw_rows: int = DEFAULT_RAW_ROWS,
    period: str = DEFAULT_PERIOD,
    output_csv: Path = Path("data/stock_AAPL_1500.csv"),
    metadata_json: Path = Path("data/dataset_metadata.json"),
) -> tuple[pd.DataFrame, DatasetMetadata]:
    """Télécharge les séances boursières historiques réelles depuis Yahoo Finance.

    Essaie d'abord `yfinance` puis bascule si nécessaire sur l'API officielle
    Yahoo Finance v8 (`query1.finance.yahoo.com`) afin d'obtenir les prix OHLC ajustés.
    """
    currency = "USD"
    source_used = "Yahoo Finance (yfinance)"
    df: pd.DataFrame | None = None

    try:
        raw = yf.download(
            tickers=ticker,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
            timeout=25,
        )
        if raw is not None and not raw.empty:
            df = _normalize_yfinance_columns(raw, ticker)
            try:
                info = yf.Ticker(ticker).fast_info
                if info and getattr(info, "currency", None):
                    currency = str(info.currency)
            except Exception:
                pass
    except Exception:
        df = None

    if df is None or df.empty:
        df, currency = _fetch_via_yahoo_chart_api(ticker=ticker, period=period)
        source_used = "Yahoo Finance (Chart API v8)"

    if len(df) > target_raw_rows:
        df = df.iloc[-target_raw_rows:].reset_index(drop=True)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, float_format="%.6f")

    meta = DatasetMetadata(
        ticker=ticker,
        company_name=DEFAULT_COMPANY_NAME,
        sector=DEFAULT_SECTOR,
        market=DEFAULT_MARKET,
        source=source_used,
        source_url=f"https://finance.yahoo.com/quote/{ticker}/history/",
        currency=currency,
        price_adjustment="Prix OHLC ajustés splits et dividendes (cohérence Low <= Open,Close <= High)",
        downloaded_at_utc=datetime.now(timezone.utc).isoformat(),
        rows=int(len(df)),
        start_date=str(df["Date"].iloc[0]),
        end_date=str(df["Date"].iloc[-1]),
        columns=list(df.columns),
        sha256=_sha256_file(output_csv),
    )

    metadata_json.parent.mkdir(parents=True, exist_ok=True)
    metadata_json.write_text(json.dumps(asdict(meta), indent=2, ensure_ascii=False), encoding="utf-8")
    return df, meta


if __name__ == "__main__":
    dataframe, info = fetch_real_stock_data()
    print(f"Téléchargement réel terminé ({info.source}) : {info.rows} séances ({info.start_date} -> {info.end_date})")
    print(dataframe.head(5).to_string(index=False))
    print(dataframe.tail(5).to_string(index=False))
