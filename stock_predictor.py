#!/usr/bin/env python3
"""
Multi-Ticker Stock Predictor & Passive Experiment Tracker
=========================================================

Tracks a configurable watchlist of stocks and ETFs (default: AMZN, MSFT, GOOGL,
NVDA, AAPL, META, SPY, QQQ) using free public internet data, stationary features,
rolling percentile ranks, a 3-model ensemble with 80% quantile bands, and a
mode-isolated SQLite database that auto-grades past forecasts once target dates
elapse.

Outputs:
  - Watchlist landing dashboard (`dashboard.html` / `docs/index.html`) with
    cross-ticker live accuracy chart, side-by-side forecasts, and plain-English
    day/monthly outlook.
  - Per-ticker detail dashboards (`<TICKER>.html`) with walk-forward equity
    curves, live accuracy charts, scored headlines, and prediction logs.
  - `LATEST_REPORT.md` for quick viewing in the GitHub mobile app.

Setup:
  pip install pandas numpy scikit-learn yfinance matplotlib requests

Usage:
  python3 stock_predictor.py                              # Live run on default 8 tickers
  python3 stock_predictor.py --tickers AMZN,NVDA,SPY      # Custom watchlist
  python3 stock_predictor.py --skip-fred --pages-dir docs # Fast GitHub Pages build
  python3 stock_predictor.py --demo                       # Offline synthetic test
  python3 stock_predictor.py --diagnose                   # Connectivity & DB check
  python3 stock_predictor.py --reset-db                   # Wipe saved logs

Disclaimer:
  Built strictly for educational and experimental exploration. Markets are noisy
  and non-stationary; historical backtests and paper-test scores do not guarantee
  future results.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import html
import io
import json
import math
import os
import platform
import re
import sqlite3
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import requests

    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# ---------------------------------------------------------------------------
# Configuration, Watchlist & Scoring Dictionaries
# ---------------------------------------------------------------------------

DEFAULT_TICKERS: List[str] = ["AMZN", "MSFT", "GOOGL", "NVDA", "AAPL", "META", "SPY", "QQQ"]
NEWS_MIN_DAYS_FOR_MODEL = 30

DEFAULT_HORIZONS: Dict[str, int] = {
    "1d": 1,   # 1 trading day
    "1w": 5,   # 1 trading week
    "2w": 10,  # 2 trading weeks
    "1m": 21,  # ~1 trading month
}

# Shared cross-asset benchmarks & Yahoo Finance macro proxies (fetched once per run)
BENCHMARK_TICKERS: Dict[str, str] = {
    "SPY": "spy",    # S&P 500
    "QQQ": "qqq",    # Nasdaq-100
    "XLY": "xly",    # Consumer Discretionary
    "IGV": "igv",    # Software / Cloud
    "SMH": "smh",    # Semiconductors
    "HYG": "hyg",    # High-Yield Credit (risk appetite)
    "UUP": "uup",    # US Dollar Index ETF
    "^VIX": "vix",   # Volatility / Fear gauge
    "^TNX": "tnx",   # 10Y Treasury Yield
    "^IRX": "irx",   # 13-Week T-Bill Yield
    "TIP": "tip",    # TIPS Inflation-Protected Bonds
    "IEF": "ief",    # 7-10Y Nominal Treasuries
}

FRED_SERIES: List[Tuple[str, str, int]] = [
    ("DGS10", "fred_dgs10", 1),
    ("T10Y2Y", "fred_t10y2y", 1),
    ("DFF", "fred_dff", 1),
    ("UMCSENT", "fred_umcsent", 20),
    ("CPIAUCSL", "fred_cpi", 25),
]

SEC_FORM_WEIGHTS: Dict[str, float] = {
    "10-K": 5.0,
    "10-Q": 4.0,
    "8-K": 3.0,
    "SC 13D": 2.5,
    "SC 13G": 2.0,
    "S-3": 2.0,
    "4": 1.0,
    "DEF 14A": 1.5,
}

FEATURE_LABELS: Dict[str, str] = {
    "ret_1d": "1d Return",
    "ret_3d": "3d Return",
    "ret_5d": "1w Return",
    "ret_10d": "2w Return",
    "ret_21d": "1m Momentum",
    "ret_63d": "3m Momentum",
    "intraday_range": "Intraday High-Low Range",
    "open_close_gap": "Open-to-Close Move",
    "vol_5d": "5d Volatility",
    "vol_21d": "21d Volatility",
    "vol_ratio": "Short/Long Volatility Ratio",
    "dist_sma20": "Distance from 20d Avg",
    "dist_sma50": "Distance from 50d Avg",
    "dist_sma200": "Distance from 200d Avg",
    "rsi_14": "14d RSI",
    "macd_hist_norm": "MACD Trend Histogram",
    "volume_z20": "Volume Surge (Z-Score)",
    "rel_str_spy_5d": "vs S&P 500 (5d)",
    "rel_str_spy_21d": "vs S&P 500 (21d)",
    "rel_str_qqq_5d": "vs Nasdaq-100 (5d)",
    "rel_str_qqq_21d": "vs Nasdaq-100 (21d)",
    "rel_str_xly_5d": "vs Retail ETF (5d)",
    "rel_str_xly_21d": "vs Retail ETF (21d)",
    "rel_str_igv_5d": "vs Cloud/Software (5d)",
    "rel_str_igv_21d": "vs Cloud/Software (21d)",
    "rel_str_smh_5d": "vs Semiconductors (5d)",
    "rel_str_smh_21d": "vs Semiconductors (21d)",
    "credit_hyg_ret_10d": "High-Yield Credit (10d)",
    "usd_uup_ret_10d": "US Dollar Trend (10d)",
    "vix_z63": "VIX Fear Z-Score (63d)",
    "vix_chg_5d": "VIX 5d Change",
    "tnx_z63": "10Y Yield Z-Score (63d)",
    "tnx_chg_21d": "10Y Yield 1m Change",
    "yf_yield_curve_10y_3m": "10Y-3M Yield Curve",
    "yf_short_rate_chg_63d": "3M T-Bill 3m Change",
    "yf_inflation_proxy_21d": "Inflation Proxy (TIP/IEF)",
    "macro_yield_curve": "10Y-2Y Yield Curve (FRED)",
    "macro_fed_funds_chg_63d": "Fed Funds 3m Change",
    "macro_consumer_sent_chg": "Consumer Sentiment Change",
    "macro_cpi_yoy": "CPI Inflation (YoY)",
    "sec_score_5d": "SEC Filing Activity (5d)",
    "sec_score_21d": "SEC Filing Activity (21d)",
    "sec_count_21d": "SEC Filing Count (21d)",
    "days_since_earnings_filing": "Days Since Earnings Filing",
    "earnings_cycle_sin": "Quarterly Earnings Cycle",
    "news_sent_3d": "News Sentiment (3d)",
    "news_sent_10d": "News Sentiment (10d)",
    "news_vol_5d": "News Volume (5d)",
    "dow_sin": "Day-of-Week Seasonality",
    "dow_cos": "Day-of-Week Seasonality",
    "month_sin": "Calendar Month Seasonality",
    "month_cos": "Calendar Month Seasonality",
    "rank_mom_21d": "Momentum Percentile Rank",
    "rank_vol_20d": "Volume Percentile Rank",
    "rank_rel_spy": "Relative Strength Rank",
    "rank_vix_calm": "Market Calmness Rank",
    "rank_sec_activity": "SEC Activity Rank",
    "composite_signal_rank": "Composite Signal Rank (1-10)",
}

BULLISH_TERMS: Dict[str, float] = {
    "beat": 1.4, "beats": 1.4, "surge": 1.5, "surges": 1.5, "soar": 1.5,
    "soars": 1.5, "rally": 1.3, "rallies": 1.3, "upgrade": 1.6, "upgrades": 1.6,
    "outperform": 1.4, "buy": 0.8, "bullish": 1.4, "record": 1.1, "growth": 1.0,
    "strong": 1.0, "profit": 1.1, "profits": 1.1, "raise": 1.2, "raises": 1.2,
    "raised": 1.2, "expand": 0.9, "expands": 0.9, "expansion": 0.9, "gain": 0.9,
    "gains": 0.9, "jump": 1.2, "jumps": 1.2, "boom": 1.2, "breakthrough": 1.2,
    "partnership": 0.9, "deal": 0.7, "ai": 0.5, "momentum": 0.8,
    "accelerate": 1.1, "accelerates": 1.1, "tops": 1.2,
}

BEARISH_TERMS: Dict[str, float] = {
    "miss": -1.5, "misses": -1.5, "plunge": -1.6, "plunges": -1.6, "drop": -1.1,
    "drops": -1.1, "fall": -1.0, "falls": -1.0, "downgrade": -1.6, "downgrades": -1.6,
    "underperform": -1.4, "sell": -0.9, "bearish": -1.4, "lawsuit": -1.3,
    "antitrust": -1.4, "ftc": -1.0, "probe": -1.1, "investigation": -1.2,
    "fine": -1.2, "fined": -1.2, "layoff": -1.1, "layoffs": -1.1, "cut": -1.0,
    "cuts": -1.0, "slump": -1.3, "slumps": -1.3, "weak": -1.1, "slowdown": -1.2,
    "slows": -1.1, "warning": -1.3, "warn": -1.2, "warns": -1.2, "loss": -1.3,
    "losses": -1.3, "decline": -1.1, "declines": -1.1, "risk": -0.7, "tariff": -1.0,
    "tariffs": -1.0, "strike": -1.0, "recall": -1.1, "outage": -1.1,
}

NEGATORS = {"not", "no", "never", "without", "fails", "failed", "unlikely", "less"}

SOURCE_TIER_WEIGHTS: Dict[str, float] = {
    "reuters": 1.5,
    "bloomberg": 1.5,
    "wall street journal": 1.5,
    "wsj": 1.5,
    "financial times": 1.4,
    "cnbc": 1.3,
    "barron": 1.3,
    "marketwatch": 1.2,
    "yahoo finance": 1.1,
    "seeking alpha": 1.0,
    "motley fool": 0.8,
}


def friendly_feature_name(col: str) -> str:
    return FEATURE_LABELS.get(col, col.replace("_", " ").title())


def describe_signal_rank(rank: int) -> str:
    if rank >= 8:
        return "Strong Favorable Regime"
    if rank >= 6:
        return "Moderately Favorable Regime"
    if rank >= 4:
        return "Mixed / Neutral Regime"
    return "Cautious / Stressed Regime"


@dataclass
class HorizonResult:
    label: str
    days: int
    n_samples: int
    model_engine: str
    ens_dir_acc: float
    high_conf_acc: float
    high_conf_count: int
    baseline_acc: float
    mae: float
    rmse: float
    spearman_ic: float
    strat_cum_ret: float
    buy_hold_cum_ret: float
    strat_sharpe: float
    strat_max_dd: float
    pred_return_pct: float
    pred_low_pct: float
    pred_high_pct: float
    pred_up_prob: float
    model_agreement: float
    signal: str
    top_features: List[Tuple[str, float]]
    equity_dates: List[pd.Timestamp]
    equity_strat: List[float]
    equity_bh: List[float]


@dataclass
class TickerBundle:
    ticker: str
    latest_date: str
    latest_close: float
    signal_rank: int
    n_days: int
    n_features: int
    news_days: int
    results: List[HorizonResult]
    headlines: pd.DataFrame
    scorecard: pd.DataFrame
    recent_logs: pd.DataFrame
    graded_history: pd.DataFrame
    graded_now: int
    logged_days: int


# ---------------------------------------------------------------------------
# SQLite Experiment Database (Multi-Ticker & Mode Isolated, WAL Enabled)
# ---------------------------------------------------------------------------

class ExperimentDB:
    """Stores per-ticker news headlines, daily forecasts, and auto-graded outcomes."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS news_headlines (
                    ticker TEXT NOT NULL,
                    date TEXT NOT NULL,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    sentiment REAL NOT NULL,
                    source_weight REAL NOT NULL,
                    weighted_score REAL NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'live',
                    PRIMARY KEY (ticker, date, title, mode)
                );

                CREATE TABLE IF NOT EXISTS predictions_log (
                    ticker TEXT NOT NULL,
                    as_of_date TEXT NOT NULL,
                    horizon TEXT NOT NULL,
                    trading_days INTEGER NOT NULL,
                    close_price REAL NOT NULL,
                    signal_rank INTEGER NOT NULL,
                    pred_return_pct REAL NOT NULL,
                    pred_low_pct REAL,
                    pred_high_pct REAL,
                    pred_up_prob REAL NOT NULL,
                    model_agreement REAL NOT NULL,
                    signal TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    target_date TEXT,
                    actual_close REAL,
                    actual_return_pct REAL,
                    direction_hit INTEGER,
                    in_band INTEGER,
                    abs_error_pct REAL,
                    graded_at TEXT,
                    PRIMARY KEY (ticker, as_of_date, horizon, mode)
                );

                CREATE TABLE IF NOT EXISTS run_history (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_timestamp TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    tickers TEXT NOT NULL,
                    as_of_date TEXT NOT NULL
                );
                """
            )

    def reset(self, mode: Optional[str] = None) -> None:
        with self._connect() as conn:
            if mode is None:
                conn.execute("DELETE FROM predictions_log")
                conn.execute("DELETE FROM news_headlines")
                conn.execute("DELETE FROM run_history")
            else:
                conn.execute("DELETE FROM predictions_log WHERE mode = ?", (mode,))
                conn.execute("DELETE FROM news_headlines WHERE mode = ?", (mode,))
                conn.execute("DELETE FROM run_history WHERE mode = ?", (mode,))

    def upsert_news(self, ticker: str, df: pd.DataFrame, mode: str) -> pd.DataFrame:
        if not df.empty:
            rows = [
                (
                    ticker,
                    str(r["date"]),
                    str(r["title"]),
                    str(r["source"]),
                    float(r["sentiment"]),
                    float(r["source_weight"]),
                    float(r["weighted_score"]),
                    mode,
                )
                for _, r in df.iterrows()
            ]
            with self._connect() as conn:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO news_headlines
                    (ticker, date, title, source, sentiment, source_weight, weighted_score, mode)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )

        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT date, title, source, sentiment, source_weight, weighted_score "
                "FROM news_headlines WHERE ticker = ? AND mode = ? ORDER BY date DESC",
                conn,
                params=(ticker, mode),
            )

    def log_predictions(
        self,
        ticker: str,
        as_of_date: str,
        close_price: float,
        signal_rank: int,
        results: List[HorizonResult],
        mode: str,
    ) -> None:
        with self._connect() as conn:
            for r in results:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO predictions_log (
                        ticker, as_of_date, horizon, trading_days, close_price, signal_rank,
                        pred_return_pct, pred_low_pct, pred_high_pct, pred_up_prob,
                        model_agreement, signal, mode,
                        target_date, actual_close, actual_return_pct, direction_hit,
                        in_band, abs_error_pct, graded_at
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        COALESCE((SELECT target_date FROM predictions_log WHERE ticker=? AND as_of_date=? AND horizon=? AND mode=?), NULL),
                        COALESCE((SELECT actual_close FROM predictions_log WHERE ticker=? AND as_of_date=? AND horizon=? AND mode=?), NULL),
                        COALESCE((SELECT actual_return_pct FROM predictions_log WHERE ticker=? AND as_of_date=? AND horizon=? AND mode=?), NULL),
                        COALESCE((SELECT direction_hit FROM predictions_log WHERE ticker=? AND as_of_date=? AND horizon=? AND mode=?), NULL),
                        COALESCE((SELECT in_band FROM predictions_log WHERE ticker=? AND as_of_date=? AND horizon=? AND mode=?), NULL),
                        COALESCE((SELECT abs_error_pct FROM predictions_log WHERE ticker=? AND as_of_date=? AND horizon=? AND mode=?), NULL),
                        COALESCE((SELECT graded_at FROM predictions_log WHERE ticker=? AND as_of_date=? AND horizon=? AND mode=?), NULL)
                    )
                    """,
                    (
                        ticker, as_of_date, r.label, r.days, close_price, signal_rank,
                        round(r.pred_return_pct, 4), round(r.pred_low_pct, 4), round(r.pred_high_pct, 4),
                        round(r.pred_up_prob, 2), round(r.model_agreement, 2), r.signal, mode,
                        ticker, as_of_date, r.label, mode,
                        ticker, as_of_date, r.label, mode,
                        ticker, as_of_date, r.label, mode,
                        ticker, as_of_date, r.label, mode,
                        ticker, as_of_date, r.label, mode,
                        ticker, as_of_date, r.label, mode,
                        ticker, as_of_date, r.label, mode,
                    ),
                )

    def log_run(self, mode: str, tickers: List[str], as_of_date: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO run_history (run_timestamp, mode, tickers, as_of_date) VALUES (?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), mode, ",".join(tickers), as_of_date),
            )

    def grade_past_predictions(self, ticker: str, close_series: pd.Series, mode: str) -> int:
        idx = close_series.index
        graded_count = 0
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

        with self._connect() as conn:
            pending = conn.execute(
                """
                SELECT as_of_date, horizon, trading_days, close_price,
                       pred_return_pct, pred_low_pct, pred_high_pct, pred_up_prob
                FROM predictions_log
                WHERE ticker = ? AND mode = ? AND graded_at IS NULL
                """,
                (ticker, mode),
            ).fetchall()

            for row in pending:
                start_dt = pd.Timestamp(row["as_of_date"])
                pos = int(idx.searchsorted(start_dt))
                if pos >= len(idx) or abs((idx[pos] - start_dt).days) > 4:
                    continue
                target_pos = pos + int(row["trading_days"])
                if target_pos < len(idx):
                    target_dt = idx[target_pos]
                    actual_close = float(close_series.iloc[target_pos])
                    base_close = float(row["close_price"])
                    actual_ret_pct = (actual_close / base_close - 1.0) * 100.0
                    pred_up = 1 if float(row["pred_up_prob"]) >= 50.0 else 0
                    actual_up = 1 if actual_ret_pct > 0.0 else 0
                    hit = 1 if pred_up == actual_up else 0
                    abs_err = abs(actual_ret_pct - float(row["pred_return_pct"]))
                    in_band = None
                    if row["pred_low_pct"] is not None and row["pred_high_pct"] is not None:
                        in_band = 1 if float(row["pred_low_pct"]) <= actual_ret_pct <= float(row["pred_high_pct"]) else 0

                    conn.execute(
                        """
                        UPDATE predictions_log
                        SET target_date = ?, actual_close = ?, actual_return_pct = ?,
                            direction_hit = ?, in_band = ?, abs_error_pct = ?, graded_at = ?
                        WHERE ticker = ? AND as_of_date = ? AND horizon = ? AND mode = ?
                        """,
                        (
                            target_dt.strftime("%Y-%m-%d"),
                            round(actual_close, 4),
                            round(actual_ret_pct, 4),
                            hit,
                            in_band,
                            round(abs_err, 4),
                            now_iso,
                            ticker,
                            row["as_of_date"],
                            row["horizon"],
                            mode,
                        ),
                    )
                    graded_count += 1
        return graded_count

    def get_run_count(self, ticker: str, mode: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(DISTINCT as_of_date) AS n FROM predictions_log WHERE ticker = ? AND mode = ?",
                (ticker, mode),
            ).fetchone()
            return int(row["n"]) if row else 0

    def get_scorecard(self, mode: str, ticker: Optional[str] = None) -> pd.DataFrame:
        where = "WHERE mode = ? AND graded_at IS NOT NULL"
        params: List[object] = [mode]
        if ticker is not None:
            where += " AND ticker = ?"
            params.append(ticker)
        with self._connect() as conn:
            return pd.read_sql_query(
                f"""
                SELECT
                    horizon,
                    COUNT(*) AS graded_n,
                    SUM(direction_hit) AS hits,
                    ROUND(AVG(direction_hit) * 100.0, 1) AS live_hit_rate_pct,
                    ROUND(AVG(CASE WHEN in_band IS NOT NULL THEN in_band END) * 100.0, 1) AS band_hit_rate_pct,
                    ROUND(AVG(abs_error_pct), 2) AS live_mae_pct,
                    ROUND(AVG(actual_return_pct), 2) AS avg_actual_ret_pct
                FROM predictions_log
                {where}
                GROUP BY horizon
                ORDER BY MIN(trading_days) ASC
                """,
                conn,
                params=params,
            )

    def get_graded_history(self, mode: str, ticker: Optional[str] = None) -> pd.DataFrame:
        where = "WHERE mode = ? AND graded_at IS NOT NULL"
        params: List[object] = [mode]
        if ticker is not None:
            where += " AND ticker = ?"
            params.append(ticker)
        with self._connect() as conn:
            return pd.read_sql_query(
                f"""
                SELECT ticker, as_of_date, target_date, horizon, trading_days,
                       pred_return_pct, pred_low_pct, pred_high_pct,
                       actual_return_pct, direction_hit, in_band, signal
                FROM predictions_log
                {where}
                ORDER BY target_date ASC, trading_days ASC
                """,
                conn,
                params=params,
            )

    def get_recent_logs(self, ticker: str, mode: str, limit: int = 16) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                """
                SELECT as_of_date, horizon, pred_return_pct, pred_up_prob, signal,
                       target_date, actual_return_pct, direction_hit
                FROM predictions_log
                WHERE ticker = ? AND mode = ?
                ORDER BY as_of_date DESC, trading_days ASC
                LIMIT ?
                """,
                conn,
                params=(ticker, mode, limit),
            )

    def get_db_stats(self) -> Dict[str, Dict[str, int]]:
        stats: Dict[str, Dict[str, int]] = {}
        with self._connect() as conn:
            for m in ("live", "demo"):
                p_n = conn.execute("SELECT COUNT(*) FROM predictions_log WHERE mode = ?", (m,)).fetchone()[0]
                g_n = conn.execute("SELECT COUNT(*) FROM predictions_log WHERE mode = ? AND graded_at IS NOT NULL", (m,)).fetchone()[0]
                n_n = conn.execute("SELECT COUNT(*) FROM news_headlines WHERE mode = ?", (m,)).fetchone()[0]
                t_n = conn.execute("SELECT COUNT(DISTINCT ticker) FROM predictions_log WHERE mode = ?", (m,)).fetchone()[0]
                stats[m] = {"tickers": t_n, "predictions": p_n, "graded": g_n, "news": n_n}
        return stats


# ---------------------------------------------------------------------------
# Data Extraction Functions (Shared Benchmarks + Per-Ticker Feeds)
# ---------------------------------------------------------------------------

def _http_get_text(url: str, headers: Dict[str, str], timeout: int = 20) -> str:
    if HAS_REQUESTS:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        return resp.text
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip":
            raw = gzip.decompress(raw)
        return raw.decode("utf-8", errors="replace")


def fetch_all_market_data(
    watchlist: List[str], start_date: str, end_date: str
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """
    Download OHLCV for all watchlist tickers and Close for shared benchmarks
    without duplicating shared tickers like SPY or QQQ.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Missing dependency 'yfinance'. Install with: pip install yfinance") from exc

    all_symbols = list(dict.fromkeys(watchlist + list(BENCHMARK_TICKERS.keys())))
    ohlcv_map: Dict[str, pd.DataFrame] = {}

    for sym in all_symbols:
        raw = yf.download(sym, start=start_date, end=end_date, auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            print(f"  [warn] No Yahoo Finance data for {sym}; skipping.")
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw.index = pd.to_datetime(raw.index).tz_localize(None)
        raw = raw[~raw.index.duplicated(keep="last")]
        ohlcv_map[sym] = raw

    bench_frames: List[pd.DataFrame] = []
    for sym, prefix in BENCHMARK_TICKERS.items():
        if sym in ohlcv_map and "Close" in ohlcv_map[sym].columns:
            bench_frames.append(ohlcv_map[sym][["Close"]].rename(columns={"Close": f"{prefix}_close"}))

    bench_df = pd.concat(bench_frames, axis=1).sort_index().ffill() if bench_frames else pd.DataFrame()

    target_dfs: Dict[str, pd.DataFrame] = {}
    for sym in watchlist:
        if sym not in ohlcv_map or "Close" not in ohlcv_map[sym].columns:
            continue
        raw = ohlcv_map[sym]
        cols = {
            "Open": "target_open",
            "High": "target_high",
            "Low": "target_low",
            "Close": "target_close",
            "Volume": "target_volume",
        }
        tdf = raw[[c for c in cols if c in raw.columns]].rename(columns=cols)
        tdf = tdf.loc[tdf["target_close"].notna()].copy()
        target_dfs[sym] = tdf

    if not target_dfs:
        raise RuntimeError("Failed to fetch price history for any watchlist ticker.")
    return target_dfs, bench_df


def fetch_fred_series(
    series_id: str, start_date: str, fred_api_key: Optional[str] = None, timeout: int = 8
) -> Optional[pd.Series]:
    if fred_api_key:
        url = (
            "https://api.stlouisfed.org/fred/series/observations"
            f"?series_id={series_id}&observation_start={start_date}"
            f"&api_key={fred_api_key}&file_type=json"
        )
        try:
            payload = json.loads(
                _http_get_text(url, headers={"User-Agent": "StockResearch/1.0", "Accept": "application/json"}, timeout=15)
            )
            obs = payload.get("observations", [])
            if not obs:
                return None
            df = pd.DataFrame(obs)
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df["value"] = pd.to_numeric(df["value"], errors="coerce")
            return df.dropna(subset=["date"]).set_index("date")["value"].sort_index()
        except Exception as exc:
            print(f"  [warn] FRED API failed for {series_id}: {exc}")
            return None

    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start_date}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/128.0.0.0 Safari/537.36",
        "Accept": "text/csv,text/plain,*/*;q=0.8",
        "Referer": f"https://fred.stlouisfed.org/series/{series_id}",
    }
    try:
        csv_text = _http_get_text(url, headers=headers, timeout=timeout)
        if csv_text.lstrip().startswith("<"):
            raise ValueError("Received HTML instead of CSV")
        raw = pd.read_csv(io.StringIO(csv_text))
        date_col, val_col = raw.columns[0], raw.columns[1]
        raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce")
        raw[val_col] = pd.to_numeric(raw[val_col], errors="coerce")
        return raw.dropna(subset=[date_col]).set_index(date_col)[val_col].sort_index()
    except Exception as exc:
        print(f"  [warn] FRED {series_id} timed out/blocked ({exc})")
        return None


def fetch_macro_data(
    trading_index: pd.DatetimeIndex, fred_api_key: Optional[str] = None
) -> pd.DataFrame:
    macro = pd.DataFrame(index=trading_index)
    start_str = (trading_index.min() - pd.Timedelta(days=460)).strftime("%Y-%m-%d")
    for idx, (series_id, col_name, lag_days) in enumerate(FRED_SERIES):
        if idx > 0 and not fred_api_key:
            time.sleep(0.3)
        s = fetch_fred_series(series_id, start_date=start_str, fred_api_key=fred_api_key)
        if s is None or s.empty:
            if not fred_api_key and idx == 0:
                print("  [info] fredgraph.csv unreachable; using Yahoo ^TNX/^IRX & TIP/IEF macro proxies instead.")
                break
            continue
        daily_idx = pd.date_range(
            min(s.index.min(), trading_index.min()),
            max(s.index.max(), trading_index.max()),
            freq="D",
        )
        macro[col_name] = s.reindex(daily_idx).ffill().reindex(trading_index).shift(lag_days)
    return macro


def fetch_sec_cik_map(user_agent: str, timeout: int = 15) -> Dict[str, str]:
    """Fetch SEC's public ticker -> 10-digit CIK map once per run."""
    url = "https://www.sec.gov/files/company_tickers.json"
    headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate", "Host": "www.sec.gov"}
    try:
        data = json.loads(_http_get_text(url, headers=headers, timeout=timeout))
        return {
            str(item["ticker"]).upper(): str(item["cik_str"]).zfill(10)
            for item in data.values()
            if "ticker" in item and "cik_str" in item
        }
    except Exception as exc:
        print(f"  [warn] Could not load SEC ticker-to-CIK directory: {exc}")
        return {}


def fetch_sec_filings_for_cik(
    cik: Optional[str], trading_index: pd.DatetimeIndex, user_agent: str, timeout: int = 15
) -> pd.DataFrame:
    sec_df = pd.DataFrame(
        0.0, index=trading_index, columns=["sec_event_score", "sec_filing_count", "sec_earnings_flag"]
    )
    if not cik:
        return sec_df
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate", "Host": "data.sec.gov"}
    try:
        payload = json.loads(_http_get_text(url, headers=headers, timeout=timeout))
        recent = payload.get("filings", {}).get("recent", {})
        dates, forms = recent.get("filingDate", []), recent.get("form", [])
        if not dates:
            return sec_df
        events = pd.DataFrame({"date": pd.to_datetime(dates), "form": forms})
        events["weight"] = events["form"].map(lambda f: SEC_FORM_WEIGHTS.get(str(f).strip(), 0.5))
        events["is_earnings"] = events["form"].isin(["10-K", "10-Q"]).astype(float)
        daily = events.groupby("date").agg(
            sec_event_score=("weight", "sum"),
            sec_filing_count=("form", "count"),
            sec_earnings_flag=("is_earnings", "max"),
        )
        for dt, row in daily.iterrows():
            pos = int(trading_index.searchsorted(dt))
            if pos < len(trading_index):
                tday = trading_index[pos]
                sec_df.loc[tday, "sec_event_score"] += row["sec_event_score"]
                sec_df.loc[tday, "sec_filing_count"] += row["sec_filing_count"]
                sec_df.loc[tday, "sec_earnings_flag"] = max(
                    sec_df.loc[tday, "sec_earnings_flag"], row["sec_earnings_flag"]
                )
    except Exception as exc:
        print(f"  [warn] SEC EDGAR fetch failed for CIK {cik}: {exc}")
    return sec_df


def score_headline(title: str, source: str = "") -> Tuple[float, float]:
    tokens = re.findall(r"[a-zA-Z0-9]+", title.lower())
    raw_score = 0.0
    for idx, tok in enumerate(tokens):
        val = BULLISH_TERMS.get(tok, 0.0) + BEARISH_TERMS.get(tok, 0.0)
        if val != 0.0:
            if set(tokens[max(0, idx - 2):idx]) & NEGATORS:
                val = -0.8 * val
            raw_score += val
    sentiment = math.tanh(raw_score / 2.5)
    src_lower = source.lower()
    weight = 1.0
    for key, w in SOURCE_TIER_WEIGHTS.items():
        if key in src_lower:
            weight = w
            break
    return sentiment, weight


def fetch_news_headlines(ticker: str, timeout: int = 12) -> pd.DataFrame:
    q = urllib.parse.quote_plus(f"{ticker} stock")
    rss_url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    records: List[Dict[str, object]] = []
    try:
        xml_text = _http_get_text(rss_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
        root = ET.fromstring(xml_text)
        for item in root.findall(".//item")[:25]:
            title = (item.findtext("title") or "").strip()
            pub_raw = (item.findtext("pubDate") or "").strip()
            source_el = item.find("source")
            source = (source_el.text or "").strip() if source_el is not None else ""
            if not title:
                continue
            try:
                pub_dt = pd.to_datetime(pub_raw, utc=True).tz_convert(None).normalize()
            except Exception:
                pub_dt = pd.Timestamp.utcnow().tz_localize(None).normalize()
            sent, weight = score_headline(title, source)
            records.append(
                {
                    "date": pub_dt.strftime("%Y-%m-%d"),
                    "title": title,
                    "source": source or "Unknown",
                    "sentiment": round(sent, 4),
                    "source_weight": weight,
                    "weighted_score": round(sent * weight, 4),
                }
            )
    except Exception as exc:
        print(f"  [warn] Google News RSS failed for {ticker}: {exc}")
    return pd.DataFrame(records)


def aggregate_daily_news(all_news: pd.DataFrame) -> pd.DataFrame:
    if all_news.empty:
        return pd.DataFrame(columns=["news_sentiment", "news_volume"])
    daily = all_news.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    rows = []
    for dt, grp in daily.groupby("date"):
        w_sum = grp["source_weight"].sum()
        avg_sent = (
            float(np.average(grp["sentiment"], weights=grp["source_weight"]))
            if w_sum > 0
            else float(grp["sentiment"].mean())
        )
        rows.append({"date": dt, "news_sentiment": avg_sent, "news_volume": float(len(grp))})
    return pd.DataFrame(rows).set_index("date").sort_index()


# ---------------------------------------------------------------------------
# Offline Multi-Ticker Synthetic Generator (--demo mode)
# ---------------------------------------------------------------------------

def generate_synthetic_watchlist(
    watchlist: List[str], years: int = 5, seed: int = 42
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    rng = np.random.default_rng(seed)
    n_days = years * 252
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)

    spy_ret = rng.normal(0.0004, 0.010, n_days)
    qqq_ret = 1.2 * spy_ret + rng.normal(0.0001, 0.006, n_days)
    xly_ret = 1.1 * spy_ret + rng.normal(0.0, 0.007, n_days)
    igv_ret = 1.15 * spy_ret + rng.normal(0.0001, 0.008, n_days)
    smh_ret = 1.35 * spy_ret + rng.normal(0.0002, 0.011, n_days)
    hyg_ret = 0.45 * spy_ret + rng.normal(0.00005, 0.004, n_days)
    uup_ret = -0.25 * spy_ret + rng.normal(0.0, 0.004, n_days)
    tip_ret = rng.normal(0.0001, 0.004, n_days)
    ief_ret = 0.7 * tip_ret + rng.normal(0.0, 0.003, n_days)

    vix = np.clip(18.0 + np.cumsum(rng.normal(0, 0.8, n_days)), 11.0, 45.0)
    tnx = np.clip(3.5 + np.cumsum(rng.normal(0, 0.04, n_days)), 1.2, 5.5)
    irx = np.clip(tnx - 0.35 + np.cumsum(rng.normal(0, 0.02, n_days)), 0.1, 5.5)

    bench_df = pd.DataFrame(
        {
            "spy_close": 420.0 * np.exp(np.cumsum(spy_ret)),
            "qqq_close": 350.0 * np.exp(np.cumsum(qqq_ret)),
            "xly_close": 160.0 * np.exp(np.cumsum(xly_ret)),
            "igv_close": 80.0 * np.exp(np.cumsum(igv_ret)),
            "smh_close": 180.0 * np.exp(np.cumsum(smh_ret)),
            "hyg_close": 77.0 * np.exp(np.cumsum(hyg_ret)),
            "uup_close": 28.0 * np.exp(np.cumsum(uup_ret)),
            "vix_close": vix,
            "tnx_close": tnx,
            "irx_close": irx,
            "tip_close": 107.0 * np.exp(np.cumsum(tip_ret)),
            "ief_close": 95.0 * np.exp(np.cumsum(ief_ret)),
        },
        index=dates,
    )

    macro_df = pd.DataFrame(
        {
            "fred_t10y2y": np.clip(0.3 + np.cumsum(rng.normal(0, 0.02, n_days)), -1.0, 1.8),
            "fred_dff": np.clip(4.5 + np.cumsum(rng.normal(0, 0.01, n_days)), 0.25, 5.5),
            "fred_umcsent": np.clip(70.0 + np.cumsum(rng.normal(0, 0.3, n_days)), 50.0, 95.0),
            "fred_cpi": 295.0 * np.exp(np.cumsum(rng.normal(0.00012, 0.0002, n_days))),
        },
        index=dates,
    )

    target_dfs: Dict[str, pd.DataFrame] = {}
    news_map: Dict[str, pd.DataFrame] = {}
    betas = {"SPY": 1.0, "QQQ": 1.2, "NVDA": 1.65, "META": 1.4, "AMZN": 1.25, "MSFT": 1.15, "GOOGL": 1.2, "AAPL": 1.1}

    for idx_t, sym in enumerate(watchlist):
        beta = betas.get(sym, 1.2)
        if sym == "SPY":
            rets = spy_ret.copy()
            base_px = 420.0
        elif sym == "QQQ":
            rets = qqq_ret.copy()
            base_px = 350.0
        else:
            rets = beta * spy_ret + rng.normal(0.00015, 0.013 + 0.001 * (idx_t % 3), n_days)
            base_px = 110.0 + idx_t * 32.0

        close = base_px * np.exp(np.cumsum(rets))
        open_p = close * (1.0 + rng.normal(0, 0.004, n_days))
        high_p = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0, 0.007, n_days)))
        low_p = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0, 0.007, n_days)))
        vol = rng.lognormal(mean=17.4, sigma=0.35, size=n_days)

        sec_score = np.zeros(n_days)
        sec_count = np.zeros(n_days)
        sec_earn = np.zeros(n_days)
        if sym not in {"SPY", "QQQ"}:
            for i in range(idx_t * 5, n_days, 63):
                sec_score[i] += 4.0
                sec_count[i] += 1.0
                sec_earn[i] = 1.0

        target_dfs[sym] = pd.DataFrame(
            {
                "target_open": open_p,
                "target_high": high_p,
                "target_low": low_p,
                "target_close": close,
                "target_volume": vol,
                "sec_event_score": sec_score,
                "sec_filing_count": sec_count,
                "sec_earnings_flag": sec_earn,
            },
            index=dates,
        )

        headlines = [
            (f"{sym} Beats Quarterly Estimates as AI Cloud Demand Accelerates", "Reuters"),
            (f"Analysts Weigh Valuation Risk on {sym} Ahead of Rate Decision", "Bloomberg"),
            (f"Institutional Momentum Builds in {sym} Following Strong Guidance", "CNBC"),
        ]
        h_rows = []
        for off, (title, src) in enumerate(headlines):
            s_val, wt = score_headline(title, src)
            h_rows.append(
                {
                    "date": dates[-1 - off].strftime("%Y-%m-%d"),
                    "title": title,
                    "source": src,
                    "sentiment": round(s_val, 4),
                    "source_weight": wt,
                    "weighted_score": round(s_val * wt, 4),
                }
            )
        news_map[sym] = pd.DataFrame(h_rows)

    return target_dfs, bench_df, macro_df, news_map


# ---------------------------------------------------------------------------
# Feature Engineering & Data Point Ranking System
# ---------------------------------------------------------------------------

def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0).rolling(window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def rolling_percentile_rank(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=max(10, window // 3)).apply(
        lambda x: float(np.sum(x <= x[-1])) / len(x), raw=True
    )


def engineer_features(ticker: str, raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, int]:
    f = pd.DataFrame(index=raw.index)
    close = raw["target_close"]

    for w in (1, 3, 5, 10, 21, 63):
        f[f"ret_{w}d"] = close.pct_change(w)

    f["intraday_range"] = (raw["target_high"] - raw["target_low"]) / close
    f["open_close_gap"] = (close - raw["target_open"]) / raw["target_open"]
    f["vol_5d"] = f["ret_1d"].rolling(5).std()
    f["vol_21d"] = f["ret_1d"].rolling(21).std()
    f["vol_ratio"] = f["vol_5d"] / f["vol_21d"].replace(0.0, np.nan)

    for win in (20, 50, 200):
        f[f"dist_sma{win}"] = close / close.rolling(win).mean() - 1.0
    f["rsi_14"] = compute_rsi(close, 14)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist_norm"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close

    log_vol = np.log1p(raw["target_volume"])
    f["volume_z20"] = (log_vol - log_vol.rolling(20).mean()) / (
        log_vol.rolling(20).std().replace(0.0, np.nan)
    )

    # Cross-asset relative strength (skip comparing a ticker against itself)
    t_lower = ticker.lower()
    for peer in ("spy", "qqq", "xly", "igv", "smh"):
        col = f"{peer}_close"
        if peer != t_lower and col in raw.columns:
            f[f"rel_str_{peer}_5d"] = f["ret_5d"] - raw[col].pct_change(5)
            f[f"rel_str_{peer}_21d"] = f["ret_21d"] - raw[col].pct_change(21)

    if "hyg_close" in raw.columns:
        f["credit_hyg_ret_10d"] = raw["hyg_close"].pct_change(10)
    if "uup_close" in raw.columns:
        f["usd_uup_ret_10d"] = raw["uup_close"].pct_change(10)
    if "vix_close" in raw.columns:
        f["vix_z63"] = (raw["vix_close"] - raw["vix_close"].rolling(63).mean()) / (
            raw["vix_close"].rolling(63).std().replace(0.0, np.nan)
        )
        f["vix_chg_5d"] = raw["vix_close"].pct_change(5)
    if "tnx_close" in raw.columns:
        f["tnx_z63"] = (raw["tnx_close"] - raw["tnx_close"].rolling(63).mean()) / (
            raw["tnx_close"].rolling(63).std().replace(0.0, np.nan)
        )
        f["tnx_chg_21d"] = raw["tnx_close"].diff(21)
    if "tnx_close" in raw.columns and "irx_close" in raw.columns:
        f["yf_yield_curve_10y_3m"] = raw["tnx_close"] - raw["irx_close"]
        f["yf_short_rate_chg_63d"] = raw["irx_close"].diff(63)
    if "tip_close" in raw.columns and "ief_close" in raw.columns:
        tip_ief = raw["tip_close"] / raw["ief_close"].replace(0.0, np.nan)
        f["yf_inflation_proxy_21d"] = tip_ief.pct_change(21)

    if "fred_t10y2y" in raw.columns and raw["fred_t10y2y"].notna().sum() > 30:
        f["macro_yield_curve"] = raw["fred_t10y2y"]
    if "fred_dff" in raw.columns and raw["fred_dff"].notna().sum() > 80:
        f["macro_fed_funds_chg_63d"] = raw["fred_dff"].diff(63)
    if "fred_umcsent" in raw.columns and raw["fred_umcsent"].notna().sum() > 30:
        f["macro_consumer_sent_chg"] = raw["fred_umcsent"].pct_change(21)
    if "fred_cpi" in raw.columns and raw["fred_cpi"].notna().sum() > 260:
        f["macro_cpi_yoy"] = raw["fred_cpi"].pct_change(252)

    if "sec_event_score" in raw.columns and raw["sec_event_score"].sum() > 0:
        f["sec_score_5d"] = raw["sec_event_score"].rolling(5).sum()
        f["sec_score_21d"] = raw["sec_event_score"].rolling(21).sum()
        f["sec_count_21d"] = raw["sec_filing_count"].rolling(21).sum()
        earn_flags = raw["sec_earnings_flag"].fillna(0.0).values
        days_since = np.full(len(earn_flags), np.nan)
        counter = np.nan
        for idx, flag in enumerate(earn_flags):
            if flag >= 1.0:
                counter = 0.0
            elif not np.isnan(counter):
                counter += 1.0
            days_since[idx] = counter
        if np.isfinite(days_since).sum() > 30:
            f["days_since_earnings_filing"] = days_since
            f["earnings_cycle_sin"] = np.sin(2 * np.pi * pd.Series(days_since, index=raw.index) / 63.0)

    news_days = int(raw["news_sentiment"].notna().sum()) if "news_sentiment" in raw.columns else 0
    if news_days >= NEWS_MIN_DAYS_FOR_MODEL:
        f["news_sent_3d"] = raw["news_sentiment"].fillna(0.0).rolling(3).mean()
        f["news_sent_10d"] = raw["news_sentiment"].fillna(0.0).rolling(10).mean()
        f["news_vol_5d"] = raw["news_volume"].fillna(0.0).rolling(5).mean()

    f["dow_sin"] = np.sin(2 * np.pi * raw.index.dayofweek / 5.0)
    f["dow_cos"] = np.cos(2 * np.pi * raw.index.dayofweek / 5.0)
    f["month_sin"] = np.sin(2 * np.pi * raw.index.month / 12.0)
    f["month_cos"] = np.cos(2 * np.pi * raw.index.month / 12.0)

    f["rank_mom_21d"] = rolling_percentile_rank(f["ret_21d"], 252)
    f["rank_vol_20d"] = rolling_percentile_rank(f["volume_z20"], 126)
    if "rel_str_spy_21d" in f.columns:
        f["rank_rel_spy"] = rolling_percentile_rank(f["rel_str_spy_21d"], 252)
    if "vix_close" in raw.columns:
        f["rank_vix_calm"] = 1.0 - rolling_percentile_rank(raw["vix_close"], 252)
    if "sec_score_21d" in f.columns:
        f["rank_sec_activity"] = rolling_percentile_rank(f["sec_score_21d"], 252)

    rank_cols = [c for c in ("rank_mom_21d", "rank_rel_spy", "rank_vix_calm", "rank_vol_20d") if c in f.columns]
    f["composite_signal_rank"] = np.ceil(f[rank_cols].mean(axis=1).clip(0.01, 1.0) * 10.0)

    non_empty = [c for c in f.columns if f[c].notna().sum() > 20 and f[c].nunique(dropna=True) > 1]
    return f[non_empty], close, news_days


# ---------------------------------------------------------------------------
# Walk-Forward Ensemble & Quantile Bands
# ---------------------------------------------------------------------------

def walk_forward_splits(n_samples: int, n_splits: int, gap: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    test_size = n_samples // (n_splits + 1)
    if test_size < 20:
        raise ValueError("Not enough samples for requested walk-forward splits.")
    for split_idx in range(n_splits):
        test_start = n_samples - (n_splits - split_idx) * test_size
        test_end = test_start + test_size
        train_end = test_start - gap
        if train_end < 60:
            continue
        yield np.arange(0, train_end), np.arange(test_start, test_end)


def _standardize_pair(X_tr: pd.DataFrame, X_te: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    med = X_tr.median()
    tr = X_tr.fillna(med).fillna(0.0).to_numpy(dtype=float)
    te = X_te.fillna(med).fillna(0.0).to_numpy(dtype=float)
    mean, std = tr.mean(axis=0), tr.std(axis=0)
    std[std == 0.0] = 1.0
    return (tr - mean) / std, (te - mean) / std


def _numpy_ridge_fit_predict(
    X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame, alpha: float = 60.0
) -> Tuple[np.ndarray, np.ndarray]:
    Z_tr, Z_te = _standardize_pair(X_tr, X_te)
    A_tr = np.hstack([np.ones((len(Z_tr), 1)), Z_tr])
    A_te = np.hstack([np.ones((len(Z_te), 1)), Z_te])
    reg = np.eye(Z_tr.shape[1] + 1) * alpha
    reg[0, 0] = 0.0
    w = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ y_tr)
    return A_te @ w, w[1:]


def _numpy_logreg_fit_predict_proba(
    X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame, alpha: float = 25.0, lr: float = 0.05, steps: int = 300
) -> np.ndarray:
    Z_tr, Z_te = _standardize_pair(X_tr, X_te)
    A_tr = np.hstack([np.ones((len(Z_tr), 1)), Z_tr])
    A_te = np.hstack([np.ones((len(Z_te), 1)), Z_te])
    w = np.zeros(A_tr.shape[1], dtype=float)
    n = float(len(Z_tr))
    for _ in range(steps):
        probs = 1.0 / (1.0 + np.exp(-np.clip(A_tr @ w, -20.0, 20.0)))
        grad = (A_tr.T @ (probs - y_tr)) / n
        pen = (alpha / n) * w
        pen[0] = 0.0
        w -= lr * (grad + pen)
    return 1.0 / (1.0 + np.exp(-np.clip(A_te @ w, -20.0, 20.0)))


def _fit_predict_ensemble(
    X_tr: pd.DataFrame, y_tr_reg: np.ndarray, y_tr_clf: np.ndarray, X_te: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if HAS_SKLEARN:
        med = X_tr.median()
        X_tr_imp = X_tr.fillna(med).fillna(0.0)
        X_te_imp = X_te.fillna(med).fillna(0.0)

        hgb_r = HistGradientBoostingRegressor(
            max_iter=120, learning_rate=0.03, max_depth=3, min_samples_leaf=25, l2_regularization=2.0, random_state=42
        ).fit(X_tr, y_tr_reg)
        rf_r = RandomForestRegressor(
            n_estimators=100, max_depth=5, min_samples_leaf=20, max_features="sqrt", n_jobs=-1, random_state=42
        ).fit(X_tr_imp, y_tr_reg)
        ridge_r = make_pipeline(StandardScaler(), Ridge(alpha=60.0)).fit(X_tr_imp, y_tr_reg)
        p_reg = 0.45 * hgb_r.predict(X_te) + 0.30 * rf_r.predict(X_te_imp) + 0.25 * ridge_r.predict(X_te_imp)

        hgb_c = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.03, max_depth=3, min_samples_leaf=25, l2_regularization=2.0, random_state=42
        ).fit(X_tr, y_tr_clf)
        rf_c = RandomForestClassifier(
            n_estimators=100, max_depth=5, min_samples_leaf=20, max_features="sqrt", n_jobs=-1, random_state=42
        ).fit(X_tr_imp, y_tr_clf)
        lr_c = make_pipeline(StandardScaler(), LogisticRegression(C=0.15, max_iter=400)).fit(X_tr_imp, y_tr_clf)

        pr1 = hgb_c.predict_proba(X_te)[:, 1]
        pr2 = rf_c.predict_proba(X_te_imp)[:, 1]
        pr3 = lr_c.predict_proba(X_te_imp)[:, 1]
        p_prob = 0.45 * pr1 + 0.30 * pr2 + 0.25 * pr3
        votes = ((pr1 >= 0.5).astype(float) + (pr2 >= 0.5).astype(float) + (pr3 >= 0.5).astype(float)) / 3.0
        return p_reg, p_prob, np.maximum(votes, 1.0 - votes)

    r1, _ = _numpy_ridge_fit_predict(X_tr, y_tr_reg, X_te, alpha=40.0)
    r2, _ = _numpy_ridge_fit_predict(X_tr, y_tr_reg, X_te, alpha=150.0)
    c1 = _numpy_logreg_fit_predict_proba(X_tr, y_tr_clf, X_te, alpha=15.0)
    c2 = _numpy_logreg_fit_predict_proba(X_tr, y_tr_clf, X_te, alpha=60.0)
    return 0.5 * (r1 + r2), 0.5 * (c1 + c2), np.where((c1 >= 0.5) == (c2 >= 0.5), 1.0, 0.5)


def spearman_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    s1, s2 = pd.Series(y_true).rank(), pd.Series(y_pred).rank()
    return 0.0 if s1.std() == 0 or s2.std() == 0 else float(s1.corr(s2))


def max_drawdown(eq: np.ndarray) -> float:
    return float((eq / np.maximum.accumulate(eq) - 1.0).min()) if len(eq) else 0.0


def evaluate_and_predict_horizon(
    features: pd.DataFrame, close: pd.Series, label: str, horizon_days: int, n_splits: int = 5
) -> HorizonResult:
    fwd_ret = close.shift(-horizon_days) / close - 1.0
    fwd_up = (fwd_ret > 0.0).astype(int)
    latest_X = features.iloc[[-1]].copy()

    valid_mask = fwd_ret.notna() & features["ret_63d"].notna()
    X = features.loc[valid_mask].copy()
    y_reg = fwd_ret.loc[valid_mask].values
    y_clf = fwd_up.loc[valid_mask].values
    if len(X) < 150:
        raise ValueError(f"Not enough history ({len(X)} rows) for {label}.")

    oof_dates, oof_t, oof_c, oof_r, oof_p = [], [], [], [], []
    for tr_idx, te_idx in walk_forward_splits(len(X), n_splits=n_splits, gap=horizon_days):
        pr, pp, _ = _fit_predict_ensemble(X.iloc[tr_idx], y_reg[tr_idx], y_clf[tr_idx], X.iloc[te_idx])
        oof_dates.extend(X.iloc[te_idx].index.tolist())
        oof_t.extend(y_reg[te_idx].tolist())
        oof_c.extend(y_clf[te_idx].tolist())
        oof_r.extend(pr.tolist())
        oof_p.extend(pp.tolist())

    if not oof_t:
        raise ValueError(f"Walk-forward splits produced 0 test rows for {label}.")

    y_t, y_c, p_reg, p_prob = np.array(oof_t), np.array(oof_c), np.array(oof_r), np.array(oof_p)
    ens_acc = float(np.mean((p_prob >= 0.5).astype(int) == y_c))
    base_acc = max(float(y_c.mean()), 1.0 - float(y_c.mean()))
    hc_mask = (p_prob >= 0.56) | (p_prob <= 0.44)
    hc_count = int(hc_mask.sum())
    hc_acc = float(np.mean((p_prob[hc_mask] >= 0.5).astype(int) == y_c[hc_mask])) if hc_count else float("nan")

    step_idx = np.arange(0, len(y_t), horizon_days)
    period_rets = y_t[step_idx]
    strat_rets = period_rets * (p_prob[step_idx] >= 0.5).astype(float)
    eq_strat, eq_bh = np.cumprod(1.0 + strat_rets), np.cumprod(1.0 + period_rets)
    sharpe = (
        float((strat_rets.mean() / strat_rets.std()) * np.sqrt(252.0 / horizon_days))
        if len(strat_rets) > 2 and strat_rets.std() > 0
        else 0.0
    )

    latest_r, latest_p, latest_ag = _fit_predict_ensemble(X, y_reg, y_clf, latest_X)
    pred_ret, pred_prob = float(latest_r[0]), float(latest_p[0])
    q10_off, q90_off = np.percentile(y_t - p_reg, [10, 90])

    if HAS_SKLEARN:
        engine = "Ensemble: HGB + RandomForest + Ridge/LogReg"
        imp_m = HistGradientBoostingRegressor(
            max_iter=120, learning_rate=0.03, max_depth=3, min_samples_leaf=25, l2_regularization=2.0, random_state=42
        ).fit(X, y_reg)
        q10_m = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.10, max_iter=100, learning_rate=0.03, max_depth=3, min_samples_leaf=25, l2_regularization=2.0, random_state=42
        ).fit(X, y_reg)
        q90_m = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.90, max_iter=100, learning_rate=0.03, max_depth=3, min_samples_leaf=25, l2_regularization=2.0, random_state=42
        ).fit(X, y_reg)
        pred_low = min(pred_ret, float(q10_m.predict(latest_X)[0]))
        pred_high = max(pred_ret, float(q90_m.predict(latest_X)[0]))
        tail_n = max(60, len(X) // 5)
        perm = permutation_importance(imp_m, X.iloc[-tail_n:], y_reg[-tail_n:], n_repeats=4, random_state=42)
        top_f = sorted(zip(X.columns.tolist(), perm.importances_mean.tolist()), key=lambda kv: kv[1], reverse=True)[:5]
    else:
        engine = "NumPy Linear Ensemble (install scikit-learn for HGB+RF)"
        pred_low = min(pred_ret, float(pred_ret + q10_off))
        pred_high = max(pred_ret, float(pred_ret + q90_off))
        _, w = _numpy_ridge_fit_predict(X, y_reg, latest_X, alpha=60.0)
        top_f = sorted(zip(X.columns.tolist(), np.abs(w).tolist()), key=lambda kv: kv[1], reverse=True)[:5]

    signal = "BULLISH" if (pred_prob >= 0.56 and pred_ret > 0) else ("BEARISH" if (pred_prob <= 0.44 and pred_ret < 0) else "NEUTRAL")

    return HorizonResult(
        label=label, days=horizon_days, n_samples=len(X), model_engine=engine,
        ens_dir_acc=ens_acc, high_conf_acc=hc_acc, high_conf_count=hc_count,
        baseline_acc=base_acc, mae=float(np.mean(np.abs(y_t - p_reg))),
        rmse=float(np.sqrt(np.mean((y_t - p_reg) ** 2))), spearman_ic=spearman_corr(y_t, p_reg),
        strat_cum_ret=float(eq_strat[-1] - 1.0), buy_hold_cum_ret=float(eq_bh[-1] - 1.0),
        strat_sharpe=sharpe, strat_max_dd=max_drawdown(eq_strat),
        pred_return_pct=pred_ret * 100.0, pred_low_pct=pred_low * 100.0, pred_high_pct=pred_high * 100.0,
        pred_up_prob=pred_prob * 100.0, model_agreement=float(latest_ag[0] * 100.0),
        signal=signal, top_features=top_f,
        equity_dates=[oof_dates[i] for i in step_idx],
        equity_strat=eq_strat.tolist(), equity_bh=eq_bh.tolist(),
    )


# ---------------------------------------------------------------------------
# Charts, Plain-English Outlook, HTML Dashboards & Markdown Report
# ---------------------------------------------------------------------------

def render_equity_chart_base64(ticker: str, results: List[HorizonResult]) -> str:
    if not HAS_MPL:
        return ""
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.2), dpi=125)
    fig.patch.set_facecolor("#0f172a")
    for idx, (ax, r) in enumerate(zip(axes.flat, results)):
        ax.set_facecolor("#1e293b")
        ax.axhline(1.0, color="#475569", lw=0.9, ls=":")
        ax.plot(r.equity_dates, r.equity_bh, label=f"Buy & Hold {ticker}", color="#94a3b8", lw=1.5, ls="--")
        ax.plot(r.equity_dates, r.equity_strat, label=f"Model Long/Flat ({r.label})", color="#38bdf8", lw=2.0)
        ax.set_title(
            f"{r.label.upper()} | Model {r.strat_cum_ret*100:+.1f}% vs B&H {r.buy_hold_cum_ret*100:+.1f}% (Sharpe {r.strat_sharpe:.2f})",
            color="#f8fafc", fontsize=9.2, pad=7,
        )
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"${y:.2f}"))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
        if idx % 2 == 0:
            ax.set_ylabel("Growth of $1", color="#94a3b8", fontsize=8.3)
        ax.tick_params(colors="#cbd5e1", labelsize=7.8)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(color="#334155", alpha=0.4, lw=0.6)
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5)
    plt.tight_layout(pad=1.6)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_live_accuracy_chart_base64(graded_df: pd.DataFrame, title_prefix: str = "") -> str:
    if not HAS_MPL or graded_df.empty:
        return ""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.7), dpi=125)
    fig.patch.set_facecolor("#0f172a")

    ax1.set_facecolor("#1e293b")
    colors = {"1d": "#38bdf8", "1w": "#22c55e", "2w": "#eab308", "1m": "#c084fc"}
    for h, grp in graded_df.groupby("horizon"):
        ax1.scatter(
            grp["pred_return_pct"], grp["actual_return_pct"],
            label=h.upper(), color=colors.get(h, "#94a3b8"),
            alpha=0.82, s=36, edgecolors="#0f172a", linewidths=0.5,
        )
    ax1.axhline(0.0, color="#64748b", lw=0.9, ls="--")
    ax1.axvline(0.0, color="#64748b", lw=0.9, ls="--")
    ax1.set_title(f"{title_prefix}Predicted vs. Actual Return (%) — Q1 & Q3 = Hits", color="#f8fafc", fontsize=9.0, pad=7)
    ax1.set_xlabel("Predicted Return (%)", color="#94a3b8", fontsize=8.2)
    ax1.set_ylabel("Actual Realized Return (%)", color="#94a3b8", fontsize=8.2)
    ax1.tick_params(colors="#cbd5e1", labelsize=7.8)
    for sp in ax1.spines.values():
        sp.set_color("#334155")
    ax1.grid(color="#334155", alpha=0.4, lw=0.6)
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.6)

    ax2.set_facecolor("#1e293b")
    ordered = graded_df.sort_values("target_date").reset_index(drop=True)
    cum_hit = ordered["direction_hit"].expanding().mean() * 100.0
    ax2.axhline(50.0, color="#94a3b8", lw=1.0, ls="--", label="50% Coin Flip")
    ax2.plot(np.arange(1, len(ordered) + 1), cum_hit, color="#22c55e", lw=2.1, label="Cumulative Live Hit Rate")
    ax2.set_ylim(0, 105)
    ax2.set_title(
        f"{title_prefix}Cumulative Hit Rate ({int(ordered['direction_hit'].sum())}/{len(ordered)} Graded)",
        color="#f8fafc", fontsize=9.0, pad=7,
    )
    ax2.set_xlabel("Graded Forecasts Over Time (#)", color="#94a3b8", fontsize=8.2)
    ax2.set_ylabel("Direction Hit Rate (%)", color="#94a3b8", fontsize=8.2)
    ax2.tick_params(colors="#cbd5e1", labelsize=7.8)
    for sp in ax2.spines.values():
        sp.set_color("#334155")
    ax2.grid(color="#334155", alpha=0.4, lw=0.6)
    ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.6)

    plt.tight_layout(pad=1.5)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def format_watchlist_outlook(bundles: List[TickerBundle]) -> Tuple[str, str]:
    """Generate plain-English Day (1d) and Monthly (1m) outlook across all tickers."""
    day_pairs = []
    mon_pairs = []
    for b in bundles:
        by_h = {r.label: r for r in b.results}
        if "1d" in by_h:
            day_pairs.append((b.ticker, by_h["1d"]))
        if "1m" in by_h:
            mon_pairs.append((b.ticker, by_h["1m"]))

    def _summarize(pairs: List[Tuple[str, HorizonResult]], period: str) -> str:
        if not pairs:
            return f"No {period} forecasts available."
        bulls = [t for t, r in pairs if r.signal == "BULLISH"]
        bears = [t for t, r in pairs if r.signal == "BEARISH"]
        top_t, top_r = max(pairs, key=lambda kv: kv[1].pred_return_pct)
        bot_t, bot_r = min(pairs, key=lambda kv: kv[1].pred_return_pct)
        avg_prob = float(np.mean([r.pred_up_prob for _, r in pairs]))
        return (
            f"Across {len(pairs)} tracked tickers for the {period}, average UP probability is {avg_prob:.0f}% "
            f"({len(bulls)} bullish, {len(bears)} bearish, {len(pairs)-len(bulls)-len(bears)} neutral). "
            f"Strongest lean: {top_t} ({top_r.pred_return_pct:+.2f}%, {top_r.pred_up_prob:.0f}% UP); "
            f"weakest lean: {bot_t} ({bot_r.pred_return_pct:+.2f}%, {bot_r.pred_up_prob:.0f}% UP)."
        )

    return _summarize(day_pairs, "next trading day (1d)"), _summarize(mon_pairs, "next month (~21d)")


BASE_CSS = """
  * { box-sizing: border-box; }
  body { background:#0f172a; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; margin:0; padding:24px; line-height:1.45; }
  .wrap { max-width:1160px; margin:0 auto; }
  a { color:#38bdf8; text-decoration:none; }
  a:hover { text-decoration:underline; }
  h1 { margin:0 0 6px; font-size:1.65rem; color:#f8fafc; }
  h2 { margin:28px 0 12px; font-size:1.08rem; color:#93c5fd; border-bottom:1px solid #1e293b; padding-bottom:6px; }
  .sub { color:#94a3b8; font-size:0.88rem; margin-bottom:16px; }
  .status-strip { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin-bottom:20px; }
  .stat-box { background:#1e293b; border:1px solid #334155; border-radius:10px; padding:12px 14px; }
  .stat-label { font-size:0.74rem; text-transform:uppercase; letter-spacing:0.04em; color:#94a3b8; }
  .stat-val { font-size:1.18rem; font-weight:700; color:#f8fafc; margin-top:4px; }
  .stat-note { font-size:0.78rem; color:#94a3b8; margin-top:3px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:14px; }
  .card { background:#1e293b; border:1px solid #334155; border-radius:10px; padding:16px; }
  .card-top { display:flex; justify-content:space-between; align-items:center; }
  .horizon { font-weight:700; font-size:0.9rem; color:#cbd5e1; }
  .badge { font-size:0.72rem; font-weight:700; padding:2px 8px; border-radius:999px; display:inline-block; }
  .big-num { font-size:1.9rem; font-weight:700; margin:8px 0 2px; }
  .range-txt { font-size:0.77rem; color:#94a3b8; margin-bottom:8px; }
  .prob-row { display:flex; justify-content:space-between; font-size:0.82rem; color:#cbd5e1; margin-bottom:6px; }
  .prob-bar { height:6px; background:#0f172a; border-radius:999px; overflow:hidden; margin-bottom:10px; }
  .prob-fill { height:100%; border-radius:999px; }
  .drivers { font-size:0.78rem; color:#94a3b8; }
  .table-wrap { overflow-x:auto; border-radius:8px; border:1px solid #334155; }
  table { width:100%; border-collapse:collapse; background:#1e293b; font-size:0.85rem; }
  th, td { padding:10px 12px; text-align:left; border-bottom:1px solid #334155; }
  th { background:#0b1220; color:#94a3b8; font-weight:600; white-space:nowrap; }
  tr:last-child td { border-bottom:none; }
  .pill { font-size:0.72rem; font-weight:700; padding:2px 8px; border-radius:999px; }
  .pill.hit { background:#22c55e22; color:#4ade80; }
  .pill.miss { background:#ef444422; color:#f87171; }
  .pill.pend { background:#64748b22; color:#94a3b8; }
  .chart { width:100%; border-radius:10px; border:1px solid #334155; margin-top:10px; }
  .muted { color:#94a3b8; font-size:0.88rem; }
  details { background:#1e293b; border:1px solid #334155; border-radius:8px; padding:12px 16px; margin-top:20px; font-size:0.85rem; }
  summary { cursor:pointer; font-weight:600; color:#93c5fd; }
  .glossary { display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:10px 18px; margin-top:12px; color:#cbd5e1; }
  .glossary b { color:#f8fafc; }
"""


def _signal_badge(signal: str) -> str:
    c = {"BULLISH": "#22c55e", "BEARISH": "#ef4444", "NEUTRAL": "#eab308"}.get(signal, "#94a3b8")
    return f"<span class='badge' style='background:{c}22;color:{c};border:1px solid {c}66'>{signal}</span>"


def build_ticker_detail_html(mode: str, b: TickerBundle, out_path: Path) -> None:
    updated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    eq_b64 = render_equity_chart_base64(b.ticker, b.results)
    live_b64 = render_live_accuracy_chart_base64(b.graded_history, title_prefix=f"{b.ticker} ")

    cards = ""
    for r in b.results:
        c = {"BULLISH": "#22c55e", "BEARISH": "#ef4444", "NEUTRAL": "#eab308"}.get(r.signal, "#94a3b8")
        prob_w = max(4.0, min(96.0, r.pred_up_prob))
        drivers = ", ".join(html.escape(friendly_feature_name(k)) for k, _ in r.top_features[:3])
        cards += f"""
        <div class="card">
          <div class="card-top"><span class="horizon">{r.label.upper()} ({r.days}d)</span>{_signal_badge(r.signal)}</div>
          <div class="big-num" style="color:{c}">{r.pred_return_pct:+.2f}%</div>
          <div class="range-txt">80% range: {r.pred_low_pct:+.1f}% to {r.pred_high_pct:+.1f}%</div>
          <div class="prob-row"><span>UP Prob: <b>{r.pred_up_prob:.1f}%</b></span><span>Agree: <b>{r.model_agreement:.0f}%</b></span></div>
          <div class="prob-bar"><div class="prob-fill" style="width:{prob_w:.1f}%;background:{c}"></div></div>
          <div class="drivers"><b>Drivers:</b> {drivers}</div>
        </div>"""

    if b.scorecard.empty:
        live_html = "<p class='muted'>No past forecasts for this ticker have elapsed yet.</p>"
    else:
        sc_rows = []
        for _, r in b.scorecard.iterrows():
            b_str = f"{r['band_hit_rate_pct']:.1f}%" if pd.notna(r["band_hit_rate_pct"]) else "—"
            sc_rows.append(
                f"<tr><td><b>{str(r['horizon']).upper()}</b></td><td>{int(r['graded_n'])}</td>"
                f"<td><b>{r['live_hit_rate_pct']:.1f}%</b> ({int(r['hits'])}/{int(r['graded_n'])})</td>"
                f"<td>{b_str}</td><td>{r['live_mae_pct']:.2f}%</td><td>{r['avg_actual_ret_pct']:+.2f}%</td></tr>"
            )
        img_tag = f"<img src='data:image/png;base64,{live_b64}' class='chart'/>" if live_b64 else ""
        live_html = (
            "<div class='table-wrap'><table><thead><tr><th>Horizon</th><th>Graded</th><th>Live Hit Rate</th>"
            "<th>80% Band Coverage</th><th>Avg Error (MAE)</th><th>Avg Actual Move</th></tr></thead>"
            f"<tbody>{''.join(sc_rows)}</tbody></table></div>{img_tag}"
        )

    bt_rows = []
    for r in b.results:
        hc = f"{r.high_conf_acc*100:.1f}% ({r.high_conf_count}d)" if not math.isnan(r.high_conf_acc) else "—"
        bt_rows.append(
            f"<tr><td><b>{r.label.upper()}</b></td><td>{r.ens_dir_acc*100:.1f}%</td><td>{hc}</td>"
            f"<td>{r.baseline_acc*100:.1f}%</td><td>{r.mae*100:.2f}%</td><td>{r.spearman_ic:+.3f}</td>"
            f"<td>{r.strat_sharpe:.2f}</td><td>{r.strat_max_dd*100:.1f}%</td>"
            f"<td>{r.strat_cum_ret*100:+.1f}% vs {r.buy_hold_cum_ret*100:+.1f}%</td></tr>"
        )

    news_rows = []
    for _, row in b.headlines.head(8).iterrows():
        sc = float(row["weighted_score"])
        col = "#22c55e" if sc > 0.1 else ("#ef4444" if sc < -0.1 else "#94a3b8")
        news_rows.append(
            f"<tr><td style='color:{col};font-weight:600'>{sc:+.2f}</td><td>{html.escape(str(row['source']))}</td>"
            f"<td>{html.escape(str(row['date']))}</td><td>{html.escape(str(row['title']))}</td></tr>"
        )

    log_rows = []
    for _, row in b.recent_logs.head(12).iterrows():
        act = f"{row['actual_return_pct']:+.2f}%" if pd.notna(row["actual_return_pct"]) else "Pending"
        pill = "<span class='pill hit'>HIT</span>" if row["direction_hit"] == 1 else ("<span class='pill miss'>MISS</span>" if row["direction_hit"] == 0 else "<span class='pill pend'>PENDING</span>")
        log_rows.append(
            f"<tr><td>{html.escape(str(row['as_of_date']))}</td><td><b>{html.escape(str(row['horizon']).upper())}</b></td>"
            f"<td>{row['pred_return_pct']:+.2f}% ({row['pred_up_prob']:.0f}% UP)</td><td>{html.escape(str(row['signal']))}</td>"
            f"<td>{act}</td><td>{pill}</td></tr>"
        )

    eq_tag = f"<img src='data:image/png;base64,{eq_b64}' class='chart'/>" if eq_b64 else ""
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{b.ticker} — Stock Experiment Detail</title><style>{BASE_CSS}</style></head>
<body><div class="wrap">
  <div style="margin-bottom:10px"><a href="index.html">&larr; Back to Watchlist Overview</a></div>
  <h1>{b.ticker} Experimental Forecast</h1>
  <div class="sub">Mode: <b>{mode.upper()}</b> &middot; Close ({b.latest_date}): <b>${b.latest_close:,.2f}</b> &middot; Signal Rank: <b>{b.signal_rank}/10</b> ({describe_signal_rank(b.signal_rank)}) &middot; Updated: {updated_at}</div>
  <h2>Latest Multi-Horizon Forecasts</h2>
  <div class="grid">{cards}</div>
  <h2>Live Forward-Test Scorecard</h2>
  {live_html}
  <h2>Walk-Forward Out-of-Sample Backtest</h2>
  <div class="table-wrap"><table><thead><tr><th>Horizon</th><th>All-Day Acc</th><th>High-Conf</th><th>Baseline</th><th>MAE</th><th>Rank IC</th><th>Sharpe</th><th>Max DD</th><th>Model vs B&amp;H</th></tr></thead><tbody>{''.join(bt_rows)}</tbody></table></div>
  {eq_tag}
  <h2>Recent Scored News Headlines</h2>
  <div class="table-wrap"><table><thead><tr><th>Score</th><th>Source</th><th>Date</th><th>Headline</th></tr></thead><tbody>{''.join(news_rows) or "<tr><td colspan='4' class='muted'>No headlines logged yet.</td></tr>"}</tbody></table></div>
  <h2>Recent Prediction Log</h2>
  <div class="table-wrap"><table><thead><tr><th>As-Of Date</th><th>Horizon</th><th>Forecast</th><th>Signal</th><th>Actual</th><th>Result</th></tr></thead><tbody>{''.join(log_rows)}</tbody></table></div>
</div></body></html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")


def build_overview_html(
    mode: str,
    bundles: List[TickerBundle],
    overall_scorecard: pd.DataFrame,
    overall_graded: pd.DataFrame,
    out_path: Path,
) -> None:
    updated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    latest_date = bundles[0].latest_date if bundles else "—"
    engine = bundles[0].results[0].model_engine if bundles else ""
    day_outlook, month_outlook = format_watchlist_outlook(bundles)

    total_graded = int(len(overall_graded))
    if total_graded > 0:
        total_hits = int(overall_graded["direction_hit"].sum())
        hit_pct = (total_hits / total_graded) * 100.0
        hit_str = f"{hit_pct:.1f}% ({total_hits}/{total_graded})"
        band_valid = overall_graded["in_band"].dropna()
        band_str = f"{band_valid.mean()*100:.1f}%" if len(band_valid) else "—"
    else:
        hit_str, band_str = "Pending", "Pending"

    all_live_chart = render_live_accuracy_chart_base64(overall_graded, title_prefix="All Tickers: ")

    wl_rows = []
    for b in bundles:
        by_h = {r.label: r for r in b.results}
        def _cell(h: str) -> str:
            r = by_h.get(h)
            if not r:
                return "—"
            return f"<b>{r.pred_return_pct:+.2f}%</b> <span class='muted'>({r.pred_low_pct:+.1f}..{r.pred_high_pct:+.1f}%)</span><br/>{_signal_badge(r.signal)} <span class='muted'>{r.pred_up_prob:.0f}% UP</span>"

        if not b.graded_history.empty:
            t_hits = int(b.graded_history["direction_hit"].sum())
            t_n = len(b.graded_history)
            acc_cell = f"<b>{t_hits/t_n*100:.1f}%</b> ({t_hits}/{t_n})"
        else:
            acc_cell = "<span class='muted'>Pending</span>"

        wl_rows.append(
            f"<tr><td><a href='{b.ticker}.html'><b>{b.ticker}</b></a><br/><span class='muted'>${b.latest_close:,.2f}</span></td>"
            f"<td><b>{b.signal_rank}/10</b></td>"
            f"<td>{_cell('1d')}</td><td>{_cell('1w')}</td><td>{_cell('1m')}</td>"
            f"<td>{acc_cell}</td></tr>"
        )

    if overall_scorecard.empty:
        sc_block = "<p class='muted'>No past predictions have elapsed yet. As weekdays pass, every ticker's forecasts grade automatically here.</p>"
    else:
        sc_rows = []
        for _, r in overall_scorecard.iterrows():
            b_str = f"{r['band_hit_rate_pct']:.1f}%" if pd.notna(r["band_hit_rate_pct"]) else "—"
            sc_rows.append(
                f"<tr><td><b>{str(r['horizon']).upper()}</b></td><td>{int(r['graded_n'])}</td>"
                f"<td><b>{r['live_hit_rate_pct']:.1f}%</b> ({int(r['hits'])}/{int(r['graded_n'])})</td>"
                f"<td>{b_str}</td><td>{r['live_mae_pct']:.2f}%</td><td>{r['avg_actual_ret_pct']:+.2f}%</td></tr>"
            )
        chart_tag = f"<img src='data:image/png;base64,{all_live_chart}' class='chart'/>" if all_live_chart else ""
        sc_block = (
            "<div class='table-wrap'><table><thead><tr><th>Horizon</th><th>Total Graded</th>"
            "<th>Cross-Ticker Hit Rate</th><th>80% Band Coverage</th><th>Avg Error (MAE)</th>"
            f"<th>Avg Actual Move</th></tr></thead><tbody>{''.join(sc_rows)}</tbody></table></div>{chart_tag}"
        )

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Multi-Ticker Stock Experiment Dashboard</title><style>{BASE_CSS}</style></head>
<body><div class="wrap">
  <h1>Multi-Ticker Experimental Forecast Dashboard</h1>
  <div class="sub">Mode: <b>{mode.upper()}</b> &middot; As of Close: <b>{latest_date}</b> &middot; Engine: {html.escape(engine)} &middot; Updated: {updated_at}</div>

  <div class="status-strip">
    <div class="stat-box"><div class="stat-label">Tracked Watchlist</div><div class="stat-val">{len(bundles)} Tickers</div><div class="stat-note">Click any ticker below for full charts</div></div>
    <div class="stat-box"><div class="stat-label">Overall Live Hit Rate</div><div class="stat-val">{hit_str}</div><div class="stat-note">Auto-graded across all horizons</div></div>
    <div class="stat-box"><div class="stat-label">80% Band Coverage</div><div class="stat-val">{band_str}</div><div class="stat-note">Actual moves landing inside 10th–90th band</div></div>
    <div class="stat-box"><div class="stat-label">Cadence</div><div class="stat-val">1d / 1w / 2w / 1m</div><div class="stat-note">{len(bundles)*4} logged forecasts per trading day</div></div>
  </div>

  <div class="stat-box" style="margin-bottom:20px">
    <div class="stat-label">Plain-English Day &amp; Monthly Outlook</div>
    <div class="stat-note" style="color:#e2e8f0;font-size:0.86rem;margin-top:6px">
      <p style="margin:0 0 6px"><b>Day Outlook:</b> {html.escape(day_outlook)}</p>
      <p style="margin:0"><b>Monthly Outlook:</b> {html.escape(month_outlook)}</p>
    </div>
  </div>

  <h2>Watchlist Forecasts &amp; Live Accuracy (Click a Ticker for Full Detail)</h2>
  <div class="table-wrap">
    <table>
      <thead><tr><th>Ticker</th><th>Rank</th><th>1-Day (1d)</th><th>1-Week (1w)</th><th>1-Month (1m)</th><th>Past Accuracy</th></tr></thead>
      <tbody>{''.join(wl_rows)}</tbody>
    </table>
  </div>

  <h2>Cross-Ticker Live Forward-Test Scorecard</h2>
  {sc_block}

  <details>
    <summary>How to Read This Dashboard (Metric Glossary)</summary>
    <div class="glossary">
      <div><b>Signal (BULLISH / BEARISH / NEUTRAL):</b> Fires BULLISH only when ensemble UP probability &ge;56% and expected return &gt;0 (or BEARISH at &le;44% and &lt;0).</div>
      <div><b>80% Band Coverage:</b> Share of realized returns that landed inside the model's predicted 10th–90th percentile range. Well-calibrated bands hover near 80%.</div>
      <div><b>Composite Signal Rank (1–10):</b> Daily decile averaging rolling 1-year percentile ranks of momentum, relative strength vs S&amp;P 500, volume surge, and VIX calmness.</div>
      <div><b>Why Track Multiple Tickers?</b> Logging 8 tickers &times; 4 horizons generates 32 graded live data points per trading day, revealing real out-of-sample accuracy much faster than a single stock.</div>
    </div>
  </details>
</div></body></html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")


def write_markdown_summary(
    bundles: List[TickerBundle], overall_scorecard: pd.DataFrame, md_path: Path
) -> None:
    latest_date = bundles[0].latest_date if bundles else "—"
    day_out, mon_out = format_watchlist_outlook(bundles)
    lines = [
        "# Multi-Ticker Stock Experiment — Latest Update",
        "",
        f"**As of Close:** `{latest_date}` | **Tracked Tickers:** `{', '.join(b.ticker for b in bundles)}`",
        "",
        "## Plain-English Outlook",
        f"- **Day:** {day_out}",
        f"- **Monthly:** {mon_out}",
        "",
        "## Watchlist Summary",
        "| Ticker | Close | Rank | 1D Forecast | 1W Forecast | 1M Forecast | Live Accuracy |",
        "| :--- | ---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for b in bundles:
        by_h = {r.label: r for r in b.results}
        def _fmt(h: str) -> str:
            r = by_h.get(h)
            return f"{r.pred_return_pct:+.2f}% ({r.signal})" if r else "—"
        if not b.graded_history.empty:
            acc = f"{b.graded_history['direction_hit'].mean()*100:.1f}% ({int(b.graded_history['direction_hit'].sum())}/{len(b.graded_history)})"
        else:
            acc = "Pending"
        lines.append(
            f"| **{b.ticker}** | ${b.latest_close:,.2f} | {b.signal_rank}/10 | {_fmt('1d')} | {_fmt('1w')} | {_fmt('1m')} | {acc} |"
        )
    lines.append("")
    lines.append("## Cross-Ticker Live Scorecard (Past Accuracy)")
    if overall_scorecard.empty:
        lines.append("_No past forecasts have elapsed yet. Grades automatically as trading days pass._")
    else:
        lines.append("| Horizon | Total Graded | Live Hit Rate | 80% Band Coverage | Avg Error (MAE) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for _, r in overall_scorecard.iterrows():
            b_str = f"{r['band_hit_rate_pct']:.1f}%" if pd.notna(r["band_hit_rate_pct"]) else "—"
            lines.append(
                f"| **{str(r['horizon']).upper()}** | {int(r['graded_n'])} | "
                f"{r['live_hit_rate_pct']:.1f}% ({int(r['hits'])}/{int(r['graded_n'])}) | {b_str} | {r['live_mae_pct']:.2f}% |"
            )
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Diagnostics & CLI Entrypoint
# ---------------------------------------------------------------------------

def run_diagnostics(args: argparse.Namespace) -> int:
    print("=" * 78)
    print("MULTI-TICKER STOCK PREDICTOR DIAGNOSTICS")
    print("=" * 78)
    print(f"Python       : {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    print(f"scikit-learn : {'OK' if HAS_SKLEARN else 'MISSING (NumPy fallback)'}")
    print(f"matplotlib   : {'OK' if HAS_MPL else 'MISSING (charts disabled)'}")
    print(f"requests     : {'OK' if HAS_REQUESTS else 'MISSING (urllib)'}")
    try:
        import yfinance as _yf  # noqa: F401
        print("yfinance     : OK")
    except ImportError:
        print("yfinance     : MISSING")
    db_path = args.output_dir / "stock_experiment.db"
    if db_path.exists():
        print(f"\nDatabase ({db_path}):")
        for m, st in ExperimentDB(db_path).get_db_stats().items():
            print(f"  mode={m:<4} | tickers={st['tickers']:<2} | predictions={st['predictions']:<5} | graded={st['graded']:<5} | news={st['news']}")
    else:
        print(f"\nDatabase     : Not created yet ({db_path})")
    print("=" * 78)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-ticker experimental stock predictor & passive dashboard.")
    parser.add_argument(
        "--tickers",
        type=str,
        default=",".join(DEFAULT_TICKERS),
        help=f"Comma-separated watchlist (default: {','.join(DEFAULT_TICKERS)}).",
    )
    parser.add_argument("--years", type=int, default=5, help="Years of historical data (default: 5).")
    parser.add_argument("--splits", type=int, default=5, help="Walk-forward folds (default: 5).")
    parser.add_argument("--output-dir", type=Path, default=Path("stock_model_output"), help="Output directory.")
    parser.add_argument("--pages-dir", type=Path, default=None, help="GitHub Pages directory (e.g. 'docs').")
    parser.add_argument("--fred-api-key", type=str, default=os.environ.get("FRED_API_KEY"))
    parser.add_argument(
        "--sec-user-agent",
        type=str,
        default=os.environ.get("SEC_USER_AGENT", "StockResearchExperiment/1.0 (research@example.com)"),
    )
    parser.add_argument("--skip-fred", action="store_true", help="Skip FRED and use Yahoo macro proxies.")
    parser.add_argument("--demo", action="store_true", help="Offline synthetic multi-ticker test.")
    parser.add_argument("--diagnose", action="store_true", help="Print environment & DB diagnostics.")
    parser.add_argument("--reset-db", action="store_true", help="Wipe stored DB logs and exit.")
    args, _ = parser.parse_known_args()
    return args


def main() -> int:
    args = parse_args()
    if args.diagnose:
        return run_diagnostics(args)

    watchlist = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    db = ExperimentDB(args.output_dir / "stock_experiment.db")

    if args.reset_db:
        db.reset(mode="demo" if args.demo else None)
        print(f"Cleared {'demo' if args.demo else 'all'} records from {db.db_path.resolve()}.")
        return 0

    use_demo = args.demo
    if not use_demo:
        try:
            import yfinance as _yf  # noqa: F401
        except ImportError:
            print("[info] 'yfinance' not installed; falling back to offline --demo mode.")
            use_demo = True

    if use_demo:
        mode = "demo"
        print(f"Running offline --demo mode across {len(watchlist)} tickers: {', '.join(watchlist)}...")
        target_dfs, bench_df, macro_df, demo_news = generate_synthetic_watchlist(watchlist, years=args.years)
        cik_map: Dict[str, str] = {}
        live_news_map: Dict[str, pd.DataFrame] = {}
    else:
        mode = "live"
        end_dt = datetime.now(timezone.utc).date() + timedelta(days=1)
        start_dt = end_dt - timedelta(days=args.years * 365 + 120)
        print(f"1/3 Fetching Yahoo Finance ({len(watchlist)} tickers + benchmarks), SEC CIK map & RSS news...")
        with ThreadPoolExecutor(max_workers=4) as pool:
            fut_mkt = pool.submit(fetch_all_market_data, watchlist, start_dt.isoformat(), end_dt.isoformat())
            fut_cik = pool.submit(fetch_sec_cik_map, args.sec_user_agent)
            fut_news = {sym: pool.submit(fetch_news_headlines, sym) for sym in watchlist}
            target_dfs, bench_df = fut_mkt.result()
            cik_map = fut_cik.result()
            live_news_map = {sym: f.result() for sym, f in fut_news.items()}

        first_idx = next(iter(target_dfs.values())).index
        if args.skip_fred:
            print("2/3 Skipping FRED (--skip-fred); using Yahoo ^TNX/^IRX & TIP/IEF macro proxies...")
            macro_df = pd.DataFrame(index=first_idx)
        else:
            print("2/3 Fetching FRED macroeconomic releases (with fail-fast Yahoo fallback)...")
            macro_df = fetch_macro_data(first_idx, fred_api_key=args.fred_api_key)
        demo_news = {}

    print(f"3/3 Training ensembles, grading past runs & building dashboards for {len(target_dfs)} tickers...")
    bundles: List[TickerBundle] = []
    all_pred_rows: List[Dict[str, object]] = []

    for sym, tdf in target_dfs.items():
        if mode == "live":
            sec_df = fetch_sec_filings_for_cik(cik_map.get(sym), tdf.index, args.sec_user_agent)
            raw_news = live_news_map.get(sym, pd.DataFrame())
            raw = pd.concat([tdf, bench_df.reindex(tdf.index).ffill(), macro_df.reindex(tdf.index).ffill(), sec_df], axis=1)
        else:
            raw_news = demo_news.get(sym, pd.DataFrame())
            raw = pd.concat([tdf, bench_df.reindex(tdf.index).ffill(), macro_df.reindex(tdf.index).ffill()], axis=1)

        all_news = db.upsert_news(sym, raw_news, mode=mode)
        daily_news = aggregate_daily_news(all_news)
        if not daily_news.empty:
            raw = raw.join(daily_news, how="left")

        features, close, news_days = engineer_features(sym, raw)
        results = [
            evaluate_and_predict_horizon(features, close, lbl, days, n_splits=args.splits)
            for lbl, days in DEFAULT_HORIZONS.items()
        ]

        latest_date = raw.index[-1].strftime("%Y-%m-%d")
        latest_close = float(close.iloc[-1])
        latest_rank = int(features["composite_signal_rank"].iloc[-1]) if "composite_signal_rank" in features.columns else 5

        if mode == "demo" and len(close) > 45:
            for offset in (35, 25, 15):
                db.log_predictions(sym, close.index[-offset].strftime("%Y-%m-%d"), float(close.iloc[-offset]), 6, results, mode)

        db.log_predictions(sym, latest_date, latest_close, latest_rank, results, mode)
        graded_now = db.grade_past_predictions(sym, close, mode=mode)
        sc = db.get_scorecard(mode=mode, ticker=sym)
        gh = db.get_graded_history(mode=mode, ticker=sym)
        rl = db.get_recent_logs(sym, mode=mode)

        bundles.append(
            TickerBundle(
                ticker=sym, latest_date=latest_date, latest_close=latest_close, signal_rank=latest_rank,
                n_days=len(raw), n_features=features.shape[1], news_days=news_days,
                results=results, headlines=all_news.head(10).reset_index(drop=True),
                scorecard=sc, recent_logs=rl, graded_history=gh,
                graded_now=graded_now, logged_days=db.get_run_count(sym, mode=mode),
            )
        )
        for r in results:
            all_pred_rows.append(
                {
                    "as_of_date": latest_date, "ticker": sym, "horizon": r.label,
                    "close": round(latest_close, 2), "signal_rank": latest_rank,
                    "pred_return_pct": round(r.pred_return_pct, 3),
                    "pred_low_pct": round(r.pred_low_pct, 3), "pred_high_pct": round(r.pred_high_pct, 3),
                    "pred_up_prob_pct": round(r.pred_up_prob, 2), "signal": r.signal,
                    "oos_ens_acc_pct": round(r.ens_dir_acc * 100, 2), "oos_sharpe": round(r.strat_sharpe, 3),
                }
            )

    if bundles:
        db.log_run(mode, [b.ticker for b in bundles], bundles[0].latest_date)

    overall_sc = db.get_scorecard(mode=mode)
    overall_gh = db.get_graded_history(mode=mode)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_pred_rows).to_csv(args.output_dir / "watchlist_predictions.csv", index=False)

    # Render overview + per-ticker detail pages into output_dir (and optional pages_dir)
    targets = [args.output_dir] + ([args.pages_dir] if args.pages_dir is not None else [])
    for dest in targets:
        dest.mkdir(parents=True, exist_ok=True)
        build_overview_html(mode, bundles, overall_sc, overall_gh, dest / "index.html")
        for b in bundles:
            build_ticker_detail_html(mode, b, dest / f"{b.ticker}.html")

    write_markdown_summary(bundles, overall_sc, args.output_dir / "LATEST_REPORT.md")
    if args.pages_dir is not None:
        write_markdown_summary(bundles, overall_sc, Path("LATEST_REPORT.md"))

    # Terminal summary
    print("=" * 84)
    print(f"MULTI-TICKER WATCHLIST REPORT  ({mode.upper()} MODE)")
    print("=" * 84)
    print(f"{'Ticker':<7} {'Close':>9} {'Rank':>5}  {'1D Forecast':<19} {'1W Forecast':<19} {'1M Forecast':<19}")
    print("-" * 84)
    for b in bundles:
        by_h = {r.label: r for r in b.results}
        f1d = f"{by_h['1d'].pred_return_pct:+.2f}% ({by_h['1d'].signal[:4]})"
        f1w = f"{by_h['1w'].pred_return_pct:+.2f}% ({by_h['1w'].signal[:4]})"
        f1m = f"{by_h['1m'].pred_return_pct:+.2f}% ({by_h['1m'].signal[:4]})"
        print(f"{b.ticker:<7} ${b.latest_close:>8,.2f} {b.signal_rank:>3}/10  {f1d:<19} {f1w:<19} {f1m:<19}")

    if not overall_sc.empty:
        print("\nCROSS-TICKER LIVE SCORECARD (Auto-Graded Past Runs):")
        print(overall_sc.to_string(index=False))

    day_out, mon_out = format_watchlist_outlook(bundles)
    print("\n" + "-" * 84)
    print("PLAIN-ENGLISH OUTLOOK")
    print("-" * 84)
    print(f"Day     : {day_out}")
    print(f"Monthly : {mon_out}")
    print("=" * 84)
    print(f"Dashboard : {(args.output_dir / 'index.html').resolve()}")
    return 0


if __name__ == "__main__":
    main()