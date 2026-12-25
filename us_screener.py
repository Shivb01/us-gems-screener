import io
import json
import os
import time
import warnings
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
import yfinance as yf

DEFAULT_MIN_MCAP_M = 500.0
MIN_PRICE = 5.0
BATCH_SIZE = 50
MAX_FUND_CANDIDATES = 250
IST = timezone(timedelta(hours=5, minutes=30))
US_SYMBOLS_CACHE = "us_symbols.json"
OUT_FILE = "us_data.json"

BENCHMARK_OPTIONS = [
    {"id": "^RUT", "label": "Russell 2000 (Small Cap)", "fallbacks": ["^RUT", "IWM"]},
    {"id": "^MID", "label": "S&P MidCap 400 (Mid Cap)", "fallbacks": ["^MID", "^SP400", "IJH", "MDY"]},
    {"id": "IJR", "label": "S&P SmallCap 600 Proxy (IJR)", "fallbacks": ["IJR", "^RUT"]},
    {"id": "VO", "label": "US Mid-Cap Equity Proxy (VO)", "fallbacks": ["VO", "MDY"]},
]


def get_us_symbols():
    urls = [
        "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
        "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
    ]
    collected = []
    for url in urls:
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            lines = [ln for ln in resp.text.splitlines() if ln and not ln.startswith("File Creation Time")]
            if len(lines) < 50:
                continue
            df = pd.read_csv(io.StringIO("\n".join(lines)), sep="|")
            if "Test Issue" in df.columns:
                df = df[df["Test Issue"] == "N"]
            if "ETF" in df.columns:
                df = df[df["ETF"] == "N"]
            col = "Symbol" if "Symbol" in df.columns else "ACT Symbol"
            if col in df.columns:
                syms = [
                    str(s).strip().replace(".", "-")
                    for s in df[col].dropna().unique()
                    if len(str(s).strip()) <= 6
                    and all(ch.isalnum() or ch == "-" for ch in str(s).strip().replace(".", "-"))
                    and any(ch.isalpha() for ch in str(s).strip())
                ]
                collected.extend(syms)
        except Exception as e:
            print(f"US symbol source failed ({url}): {e}")

    symbols = sorted(set(collected))
    if len(symbols) > 500:
        with open(US_SYMBOLS_CACHE, "w", encoding="utf-8") as f:
            json.dump(symbols, f)
        return symbols
    if os.path.exists(US_SYMBOLS_CACHE):
        with open(US_SYMBOLS_CACHE, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if len(cached) > 200:
            return cached
    return ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AMD", "PLTR", "AVGO"]


def resample_ohlc(df, rule):
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    return df.resample(rule).agg(agg).dropna()


def extract_symbol_df(raw, sym, is_single):
    if raw is None or getattr(raw, "empty", True):
        return None
    if is_single:
        sdf = raw.copy()
        if isinstance(sdf.columns, pd.MultiIndex):
            sdf.columns = sdf.columns.get_level_values(0)
        return sdf.dropna(subset=["Close"])
    if not isinstance(raw.columns, pd.MultiIndex):
        return None
    lvl0 = set(raw.columns.get_level_values(0))
    lvl1 = set(raw.columns.get_level_values(1))
    if sym in lvl0:
        sdf = raw[sym].copy()
    elif sym in lvl1:
        sdf = raw.xs(sym, level=1, axis=1).copy()
    else:
        return None
    if isinstance(sdf.columns, pd.MultiIndex):
        sdf.columns = sdf.columns.get_level_values(0)
    return sdf.dropna(subset=["Close"])


def fetch_benchmarks():
    out = {}
    for opt in BENCHMARK_OPTIONS:
        loaded = None
        for ticker in opt["fallbacks"]:
            try:
                df = yf.download(ticker, period="5y", interval="1d", auto_adjust=True, progress=False, threads=False)
                if df is None or df.empty or len(df) < 100:
                    continue
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df.dropna(subset=["Close"])
                w_df = resample_ohlc(df, "W-FRI")
                m_df = resample_ohlc(df, "ME")
                loaded = {
                    "id": opt["id"],
                    "label": opt["label"],
                    "resolved_symbol": ticker,
                    "d": {idx.strftime("%Y-%m-%d"): round(float(r["Close"]), 2) for idx, r in df.iterrows()},
                    "w": {idx.strftime("%Y-%m-%d"): round(float(r["Close"]), 2) for idx, r in w_df.iterrows()},
                    "m": {idx.strftime("%Y-%m-%d"): round(float(r["Close"]), 2) for idx, r in m_df.iterrows()},
                }
                print(f"Benchmark {opt['id']} -> {ticker} ({len(loaded['w'])} weekly bars)")
                break
            except Exception as e:
                print(f"Benchmark fallback failed ({ticker}): {e}")
        if loaded:
            out[opt["id"]] = loaded
    return out


def calc_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def check_comp_mom_macd_cross(w_df, bench_w_map, lookback_weeks=5):
    if not bench_w_map or len(w_df) < 40:
        return False, None
    closes = w_df["Close"].astype(float)
    dates = [pd.Timestamp(idx).strftime("%Y-%m-%d") for idx in w_df.index]

    ratios, last_b = [], None
    for c, d in zip(closes.values, dates):
        if d in bench_w_map and bench_w_map[d] > 0:
            last_b = bench_w_map[d]
        ratios.append(c / last_b if (last_b and last_b > 0) else np.nan)

    ratio_s = pd.Series(ratios, index=w_df.index).dropna()
    if len(ratio_s) < 30:
        return False, None

    ema20_r = ratio_s.ewm(span=20, adjust=False).mean()
    diff_s = ema20_r - ema20_r.ewm(span=5, adjust=False).mean()
    macd_s = closes.ewm(span=12, adjust=False).mean() - closes.ewm(span=26, adjust=False).mean()
    sig_s = macd_s.ewm(span=9, adjust=False).mean()

    aligned = pd.DataFrame({"diff": diff_s, "macd": macd_s, "sig": sig_s}).dropna().tail(60)
    if len(aligned) < lookback_weeks + 2:
        return False, None

    latest_diff = float(aligned["diff"].iloc[-1])
    if float(aligned["macd"].iloc[-1]) <= float(aligned["sig"].iloc[-1]):
        return False, round(latest_diff, 6)

    d_min, d_max = aligned["diff"].min(), aligned["diff"].max()
    m_min, m_max = aligned["macd"].min(), aligned["macd"].max()
    if (d_max - d_min) == 0 or (m_max - m_min) == 0:
        return False, round(latest_diff, 6)

    d_norm = (aligned["diff"] - d_min) / (d_max - d_min)
    m_norm = (aligned["macd"] - m_min) / (m_max - m_min)
    crossed_up = any(
        (d_norm.iloc[k - 1] <= m_norm.iloc[k - 1]) and (d_norm.iloc[k] > m_norm.iloc[k])
        for k in range(-lookback_weeks, 0)
    )
    return bool(crossed_up), round(latest_diff, 6)


def format_candles(df, limit=250):
    sub = df.tail(limit)
    return [
        {
            "t": idx.strftime("%Y-%m-%d"),
            "o": round(float(r["Open"]), 2),
            "h": round(float(r["High"]), 2),
            "l": round(float(r["Low"]), 2),
            "c": round(float(r["Close"]), 2),
        }
        for idx, r in sub.iterrows()
    ]


def fetch_us_fundamentals(sym):
    t = yf.Ticker(sym)
    info = {}
    for attempt in range(2):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                info = t.info or {}
            if info:
                break
        except Exception:
            time.sleep(1.0 * (attempt + 1))

    mcap_usd = info.get("marketCap")
    if not mcap_usd or (float(mcap_usd) / 1e6) < DEFAULT_MIN_MCAP_M:
        return None

    roe = info.get("returnOnEquity")
    pb = info.get("priceToBook")
    ps = info.get("priceToSalesTrailing12Months")
    pe = info.get("trailingPE")
    rev_g = info.get("revenueGrowth")
    de = info.get("debtToEquity")
    sector = info.get("sector") or "Other"

    return {
        "name": info.get("shortName") or sym,
        "sector": sector,
        "industry": info.get("industry") or sector,
        "mcap_m": round(float(mcap_usd) / 1e6, 1),
        "pb": round(pb, 2) if isinstance(pb, (int, float)) and pb > 0 else None,
        "roce": round(roe * 100, 2) if isinstance(roe, (int, float)) else None,
        "ps": round(ps, 2) if isinstance(ps, (int, float)) and ps > 0 else None,
        "sales_growth": round(rev_g * 100, 2) if isinstance(rev_g, (int, float)) else None,
        "pe": round(pe, 2) if isinstance(pe, (int, float)) and pe > 0 else None,
        "de": round(de / 100, 2) if isinstance(de, (int, float)) else None,
    }


def score_and_rank(records):
    if not records:
        return []
    df = pd.DataFrame(records)
    p_pb = ((1 - df["pb"].rank(pct=True)) * 100).fillna(50.0)
    p_roce = (df["roce"].rank(pct=True) * 100).fillna(50.0)
    p_ps = ((1 - df["ps"].rank(pct=True)) * 100).fillna(50.0)
    p_down = ((1 - df["down_pct"].rank(pct=True)) * 100).fillna(50.0)
    p_sales = (df["sales_growth"].rank(pct=True) * 100).fillna(50.0)
    p_pe = ((1 - df["pe"].rank(pct=True)) * 100).fillna(50.0)
    p_de = ((1 - df["de"].rank(pct=True)) * 100).fillna(50.0)

    df["score"] = (
        0.20 * p_pb + 0.20 * p_roce + 0.20 * p_ps + 0.15 * p_down
        + 0.10 * p_sales + 0.10 * p_pe + 0.05 * p_de
    ).round(1)
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df.replace({np.nan: None}).to_dict(orient="records")


def main():
    symbols = get_us_symbols()
    benchmarks = fetch_benchmarks()
    default_bench_id = "^RUT" if "^RUT" in benchmarks else next(iter(benchmarks.keys()), None)
    default_bench_w = benchmarks[default_bench_id]["w"] if default_bench_id else {}

    raw_dfs, candidate_scores = {}, {}
    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i : i + BATCH_SIZE]
        raw = None
        for attempt in range(2):
            try:
                raw = yf.download(
                    batch, period="5y", interval="1d", group_by="ticker",
                    auto_adjust=True, progress=False, threads=False
                )
                if raw is not None and not raw.empty:
                    break
            except Exception:
                time.sleep(1.5 * (attempt + 1))

        is_single = len(batch) == 1
        for sym in batch:
            try:
                sdf = extract_symbol_df(raw, sym, is_single)
                if sdf is None or len(sdf) < 200:
                    continue
                last_close = float(sdf["Close"].iloc[-1])
                if last_close < MIN_PRICE:
                    continue
                high_52w = float(sdf["High"].tail(252).max())
                ratio_52w = last_close / high_52w if high_52w > 0 else 0.0

                w_df = resample_ohlc(sdf, "W-FRI")
                w_rsi = calc_rsi(w_df["Close"], 14)
                m_df = resample_ohlc(sdf, "ME")
                m_rsi = calc_rsi(m_df["Close"], 14)

                near_weekly = len(w_rsi) >= 2 and w_rsi.iloc[-1] > 56
                near_monthly = len(m_rsi) >= 2 and m_rsi.iloc[-1] > 56
                near_cm, _ = check_comp_mom_macd_cross(w_df, default_bench_w, lookback_weeks=5)

                if near_monthly or near_weekly or (ratio_52w > 0.76) or near_cm:
                    raw_dfs[sym] = sdf
                    candidate_scores[sym] = ratio_52w + (0.2 if near_cm else 0.0)
            except Exception:
                continue
        time.sleep(0.4)

    cand_list = [
        sym for sym, _ in sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)[:MAX_FUND_CANDIDATES]
    ]

    passed = {"monthly_rsi": [], "weekly_rsi": [], "high_52w": [], "cm_macd": []}
    fund_map, tech_map, charts = {}, {}, {}

    for sym in cand_list:
        f = fetch_us_fundamentals(sym)
        if not f:
            continue
        sdf = raw_dfs[sym]
        last_close = float(sdf["Close"].iloc[-1])
        high_52w = float(sdf["High"].tail(252).max())
        down_pct = round(((high_52w - last_close) / high_52w) * 100, 2)

        w_df = resample_ohlc(sdf, "W-FRI")
        w_rsi = calc_rsi(w_df["Close"], 14)
        m_df = resample_ohlc(sdf, "ME")
        m_rsi = calc_rsi(m_df["Close"], 14)

        hit_52w = last_close > (0.80 * high_52w)
        hit_weekly = len(w_rsi) >= 2 and w_rsi.iloc[-1] > 60 and w_rsi.iloc[-2] <= 60
        hit_monthly = len(m_rsi) >= 2 and m_rsi.iloc[-1] > 60 and m_rsi.iloc[-2] <= 60

        cm_diffs = {}
        hit_any_cm = False
        for b_id, b_obj in benchmarks.items():
            ok, diff_val = check_comp_mom_macd_cross(w_df, b_obj["w"], lookback_weeks=5)
            cm_diffs[b_id] = diff_val
            if ok:
                hit_any_cm = True

        if not (hit_52w or hit_weekly or hit_monthly or hit_any_cm):
            continue

        if hit_monthly:
            passed["monthly_rsi"].append(sym)
        if hit_weekly:
            passed["weekly_rsi"].append(sym)
        if hit_52w:
            passed["high_52w"].append(sym)
        if hit_any_cm:
            passed["cm_macd"].append(sym)

        fund_map[sym] = f
        tech_map[sym] = {
            "cmp": round(last_close, 2),
            "down_pct": down_pct,
            "w_rsi": round(float(w_rsi.iloc[-1]), 1) if len(w_rsi) else None,
            "m_rsi": round(float(m_rsi.iloc[-1]), 1) if len(m_rsi) else None,
            "cm_diffs": cm_diffs,
        }
        charts[sym] = {
            "d": format_candles(sdf, 250),
            "w": format_candles(w_df, 120),
            "m": format_candles(m_df, 60),
        }
        time.sleep(0.2)

    screens_out = {}
    for key, sym_list in passed.items():
        rows = []
        for sym in sym_list:
            if sym in fund_map:
                rows.append({"symbol": sym, **tech_map[sym], **fund_map[sym]})
        screens_out[key] = score_and_rank(rows)

    counts = {k: len(v) for k, v in screens_out.items()}
    print(f"Screen counts: {counts} | Screened charts: {len(charts)}")
    if sum(counts.values()) == 0:
        raise RuntimeError(f"All US screens empty ({counts}); preserving existing {OUT_FILE}.")

    payload = {
        "updated_at": datetime.now(IST).strftime("%d %b %Y, %I:%M %p IST"),
        "default_benchmark": default_bench_id,
        "benchmarks": {
            k: {"id": v["id"], "label": v["label"], "resolved_symbol": v["resolved_symbol"]}
            for k, v in benchmarks.items()
        },
        "screens": screens_out,
        "charts": charts,
    }
    tmp_file = OUT_FILE + ".tmp"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    os.replace(tmp_file, OUT_FILE)


if __name__ == "__main__":
    main()
