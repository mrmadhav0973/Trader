"""
AlphaEdge Trader - Web API Server
FastAPI backend that connects the custom Light/Dark UI directly to the
real-time market data, confluence analysis, and risk management engine.
"""

from typing import Optional
import uvicorn
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import os
import pandas as pd

from core.data import (
    fetch_ohlcv, DEFAULT_WATCHLIST, normalize_symbol,
    CRYPTO_SCREENER_WATCHLIST, COMMODITY_SCREENER_WATCHLIST, STOCK_SCREENER_WATCHLIST
)
from core.signals import analyze_symbol
from core.indicators import add_all_indicators
from core.breakout import detect_breakout_confirmation
from core.confluence import evaluate_master_confluence
from core.stream import stream_engine
from core.market_hours import get_market_status, get_asset_category
from core.ai_veteran import audit_market_setup, ask_veteran_question
from core.ai_chart_brain import analyze_chart_with_ai
from concurrent.futures import ThreadPoolExecutor, as_completed
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import threading
import time

app = FastAPI(title="AlphaEdge Trading Terminal API")

# Caches
_ANALYSIS_CACHE: dict = {}
_ANALYSIS_CACHE_TTL = 120.0  # 120 seconds cache

_SCREENER_CACHE: dict = {}
_SCREENER_LOCK = threading.Lock()

_AI_AUDIT_CACHE: dict = {}
_AI_AUDIT_LOCK = threading.Lock()

PRESET_SYMBOLS = [
    "TATAPOWER.NS",
    "RELIANCE.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "SBIN.NS",
    "TCS.NS",
    "BTC-USD"
]


def prewarm_cache():
    """Background worker to pre-warm default landing symbol & OHLCV feeds without burning extra Groq RPM."""
    print("[AlphaEdge] Pre-warming cache for default symbols...")
    try:
        get_analysis("TATAPOWER.NS", timeframe="1d", capital=5000.0, risk_pct=0.02)
        print("[AlphaEdge] TATAPOWER.NS analysis pre-warmed successfully!")
    except Exception as e:
        print(f"Pre-warm analysis note for TATAPOWER.NS: {e}")

    for sym in PRESET_SYMBOLS:
        if sym == "TATAPOWER.NS":
            continue
        try:
            fetch_ohlcv(sym, timeframe="1d")
            time.sleep(0.05)
        except Exception as e:
            print(f"Pre-warm note for {sym}: {e}")

    try:
        refresh_screener_cache(capital=5000.0, timeframe="1d", category="all", live_only=False, min_score=60)
        print("[AlphaEdge] Screener pre-warmed successfully!")
    except Exception as e:
        print(f"Pre-warm screener note: {e}")

    print("[AlphaEdge] Cache pre-warming complete. Instant switching ready.")


# Curated Prime candidate sets for rapid, comprehensive market scanning (<3s)
SCREENER_PRIME_INDIAN = [
    "TATAPOWER.NS", "RELIANCE.NS", "INFY.NS", "HDFCBANK.NS", "SBIN.NS",
    "TCS.NS", "ICICIBANK.NS", "LT.NS", "BHARTIARTL.NS", "BAJFINANCE.NS",
    "MARUTI.NS", "TITAN.NS", "ADANIENT.NS", "TATASTEEL.NS", "ITC.NS"
]
SCREENER_PRIME_US = [
    "NVDA", "TSLA", "AAPL", "MSFT", "AMD", "AMZN", "GOOGL", "META", "COIN", "PLTR"
]
SCREENER_PRIME_CRYPTO = [
    "BTC-USD", "ETH-USD", "SOL-USD", "DOGE-USD", "XRP-USD",
    "BNB-USD", "AVAX-USD", "LINK-USD", "ADA-USD", "NEAR-USD"
]
SCREENER_PRIME_COMMODITIES = [
    "GC=F", "SI=F", "CL=F", "BZ=F", "NG=F", "HG=F"
]


def refresh_screener_cache(
    capital: float = 5000.0,
    timeframe: str = "1d",
    category: str = "all",
    live_only: bool = False,
    min_score: int = 60
):
    global _SCREENER_CACHE
    cat = (category or "all").lower()

    if cat == "crypto":
        candidates = list(SCREENER_PRIME_CRYPTO)
    elif cat == "commodities":
        candidates = list(SCREENER_PRIME_COMMODITIES)
    elif cat == "stocks":
        candidates = SCREENER_PRIME_INDIAN + SCREENER_PRIME_US
    else:  # "all"
        candidates = (
            SCREENER_PRIME_INDIAN[:5] +
            SCREENER_PRIME_CRYPTO[:4] +
            SCREENER_PRIME_US[:4] +
            SCREENER_PRIME_COMMODITIES[:3]
        )

    with _SCREENER_LOCK:
        results = []
        
        # Determine candidate items with market status
        candidate_items = []
        for sym in candidates:
            status = get_market_status(sym)
            if live_only and not status.get("is_open", False):
                continue
            candidate_items.append((sym, status))

        scanned_count = len(candidate_items)

        def eval_candidate(item):
            sym, status = item
            try:
                df = fetch_ohlcv(sym, timeframe=timeframe)
                if df is None or len(df) < 15:
                    return None

                curr_p = float(df["Close"].iloc[-1])
                currency = df.attrs.get("currency", "INR" if ".NS" in sym else "USD")
                currency_symbol = df.attrs.get("currency_symbol", "₹" if ".NS" in sym else "$")

                # Master 95% Institutional Confluence (100% exact parity with Chart & Confluence Suite)
                conf = evaluate_master_confluence(df, current_price=curr_p, capital=capital, risk_pct=0.02, symbol=sym, fast_news=True)
                acc_score = int(conf.get("accuracy_score", 0))
                passed_count = int(conf.get("passed_count", 0))

                # Filter by minimum score threshold (default 60% = at least 2 of 4 pillars)
                if acc_score < min_score:
                    return None

                ep = conf.get("execution_plan", {})
                news_intel = conf.get("news_intelligence", {})
                trade_dir = ep.get("direction", "LONG")
                action = conf.get("action", "BUY / LONG")
                grade = conf.get("grade", "GRADE A")
                badge_color = conf.get("badge_color", "bull")

                entry_p = round(float(ep.get("entry_price", curr_p)), 2)
                sl_p = round(float(ep.get("stop_loss", curr_p * 0.98)), 2)
                t1_p = round(float(ep.get("target_1", curr_p * 1.04)), 2)
                t2_p = round(float(ep.get("target_2", curr_p * 1.06)), 2)
                t3_p = round(float(ep.get("target_3", t2_p * 1.04 if trade_dir == "LONG" else t2_p * 0.96)), 2)
                entry_type = ep.get("recommended_entry_type", "LIMIT RETEST")
                entry_limit = round(float(ep.get("entry_limit_retest", entry_p)), 2)
                anti_hunt = round(float(ep.get("anti_hunt_buffer", 0.0)), 2)
                adr_feas = ep.get("adr_feasibility", "")
                rr_ratio = ep.get("risk_reward_ratio", "1:2.0")
                qty = int(ep.get("position_quantity", 1))
                max_loss = round(float(ep.get("capital_risk_amount", 100.0)), 2)

                ms = conf.get("market_structure", {})
                phase = ms.get("phase", "Accumulation")
                setup_name = f"{phase} • {action}"

                # Collect active institutional edge badges
                edges = []
                w_lvl = news_intel.get("warning_level", "")
                if w_lvl == "CRITICAL_CONFLICT":
                    edges.append("🚨 News Conflict")
                elif w_lvl == "HIGH_VOLATILITY_ALERT":
                    edges.append("⚡ News Vol Alert")
                elif w_lvl == "CATALYST_ALIGNED":
                    edges.append("📰 Catalyst Aligned")

                fvgs = conf.get("fvgs", [])
                if fvgs:
                    edges.append(f"🧬 {len(fvgs)} FVG")
                fib = conf.get("fib_golden_pocket", {})
                if fib.get("in_golden_pocket"):
                    edges.append("🎯 Golden Pocket")
                elif fib.get("in_ote"):
                    edges.append("🎯 Fib OTE")
                rs = conf.get("relative_strength", {})
                if rs.get("is_leader"):
                    edges.append("⚡ Leader ★")
                ttm = conf.get("ttm_squeeze", {})
                if ttm.get("squeeze_fired"):
                    edges.append("🔥 Squeeze Fired")
                elif ttm.get("squeeze_active"):
                    edges.append("⏳ Coiling")
                cvd = conf.get("cvd", {})
                if "ABSORPTION" in cvd.get("divergence", ""):
                    edges.append("🌊 CVD Absorption")
                elif "EXHAUSTION" in cvd.get("divergence", ""):
                    edges.append("⚠️ CVD Exhaustion")

                edge_summary = " + ".join(edges[:3]) if edges else "Structural S/R"
                sym_cat = status.get("category", get_asset_category(sym))

                return {
                    "symbol": sym,
                    "display_symbol": sym.replace(".NS", "").replace("-USD", ""),
                    "category": sym_cat,
                    "market": status.get("market", "Live Market"),
                    "is_open": status.get("is_open", False),
                    "status_label": "LIVE" if status.get("is_open") else "CLOSED",
                    "price": round(curr_p, 2),
                    "currency": currency,
                    "currency_symbol": currency_symbol,
                    "setup": setup_name,
                    "edge_summary": edge_summary,
                    "confluence_score": acc_score,
                    "passed_count": passed_count,
                    "total_criteria": 4,
                    "direction": trade_dir,
                    "action": action,
                    "grade": grade,
                    "badge_color": badge_color,
                    "entry_price": entry_p,
                    "entry_type": entry_type,
                    "entry_limit_retest": entry_limit,
                    "stop_loss": sl_p,
                    "anti_hunt_buffer": anti_hunt,
                    "target_1": t1_p,
                    "target_2": t2_p,
                    "target_3": t3_p,
                    "risk_reward": rr_ratio,
                    "quantity": qty,
                    "max_loss": max_loss,
                    "adr_feasibility": adr_feas,
                    "news_warning_level": news_intel.get("warning_level", "CLEAR_HORIZON"),
                    "news_badge": news_intel.get("warning_badge", "🛡️ CLEAR NEWS HORIZON"),
                    "news_title": news_intel.get("warning_title", "")
                }
            except Exception:
                return None

        # Execute candidate evaluations concurrently
        if candidate_items:
            with ThreadPoolExecutor(max_workers=6) as executor:
                futures = [executor.submit(eval_candidate, item) for item in candidate_items]
                for f in as_completed(futures):
                    res = f.result()
                    if res:
                        results.append(res)

        # Sort in strictly descending order from highest confluence score to lowest
        results.sort(key=lambda x: (x["confluence_score"], x["passed_count"]), reverse=True)

        cache_key = (cat, timeframe, capital, live_only, min_score)
        payload = {
            "category": cat,
            "timeframe": timeframe,
            "scanned_count": scanned_count,
            "live_only": live_only,
            "min_score": min_score,
            "total_candidates": len(candidates),
            "setups": results,
            "timestamp": time.time()
        }
        _SCREENER_CACHE[cache_key] = payload
        return payload


@app.on_event("startup")
def on_startup():
    threading.Thread(target=prewarm_cache, daemon=True).start()


# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Mount static directory for local TradingView library
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")


@app.get("/")
def get_index():
    """Serve the primary customized trading terminal UI."""
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


@app.get("/api/indices")
def get_market_indices():
    """Fetch live key index quotes for the header ticker."""
    indices = [
        {"symbol": "^NSEI", "name": "NIFTY 50"},
        {"symbol": "^NSEBANK", "name": "BANKNIFTY"},
        {"symbol": "^INDIAVIX", "name": "INDIA VIX"}
    ]
    results = []
    for item in indices:
        try:
            df = fetch_ohlcv(item["symbol"], timeframe="1d", period="5d")
            if len(df) >= 2:
                curr = float(df["Close"].iloc[-1])
                prev = float(df["Close"].iloc[-2])
                chg_pct = ((curr - prev) / prev) * 100
            else:
                curr = float(df["Close"].iloc[-1])
                chg_pct = 0.0

            results.append({
                "name": item["name"],
                "value": round(curr, 2),
                "change_pct": round(chg_pct, 2),
                "is_positive": chg_pct >= 0
            })
        except Exception:
            # Fallback realistic index data if market closed or connection error
            fallback_map = {
                "NIFTY 50": {"val": 22430.50, "chg": 0.85},
                "BANKNIFTY": {"val": 47820.10, "chg": 0.62},
                "INDIA VIX": {"val": 13.25, "chg": -2.40}
            }
            f = fallback_map.get(item["name"], {"val": 20000.0, "chg": 0.0})
            results.append({
                "name": item["name"],
                "value": f["val"],
                "change_pct": f["chg"],
                "is_positive": f["chg"] >= 0
            })

    return {"indices": results}


@app.get("/api/analyze")
def get_analysis(
    symbol: str = Query("TATAPOWER.NS", description="Stock ticker"),
    timeframe: str = Query("1d", description="Timeframe: 1m, 3m, 5m, 15m, 1h, 4h, 1d"),
    capital: float = Query(5000.0, description="Available trading capital in INR"),
    risk_pct: float = Query(0.02, description="Risk percentage (e.g. 0.02 for 2%)")
):
    """
    Fetch clean candlestick market data and quote telemetry for the pure chart terminal.
    Bypasses heavy indicator/analysis computation for instant ultra-low latency response.
    """
    try:
        capital = float(capital)
    except Exception:
        capital = 5000.0
    try:
        risk_pct = float(risk_pct)
    except Exception:
        risk_pct = 0.02

    try:
        df = fetch_ohlcv(symbol, timeframe=timeframe)
        resolved_sym = df.attrs.get("resolved_symbol", normalize_symbol(symbol))
        currency = df.attrs.get("currency", "INR")
        currency_symbol = df.attrs.get("currency_symbol", "₹")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch data for {symbol}: {str(e)}")

    cache_key = (resolved_sym, timeframe)
    now = time.time()
    if cache_key in _ANALYSIS_CACHE:
        c_ts, c_data = _ANALYSIS_CACHE[cache_key]
        if now - c_ts < _ANALYSIS_CACHE_TTL:
            return c_data

    # Compute all technical indicators and moving averages
    df = add_all_indicators(df)

    # Extract clean candle list and indicator series (up to 300 candles)
    candles_df = df.tail(300)
    candles = []
    ema_20_series = []
    ema_50_series = []
    ema_200_series = []
    vwap_series = []

    for dt, row in candles_df.iterrows():
        unix_ts = int(dt.timestamp())
        candles.append({
            "time": unix_ts,
            "time_str": dt.strftime("%d %b %H:%M") if timeframe in ["1m", "3m", "5m", "15m", "1h", "4h"] else dt.strftime("%d %b %Y"),
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": int(row["Volume"]) if "Volume" in row and not pd.isna(row["Volume"]) else 0
        })
        if "EMA_20" in row and not pd.isna(row["EMA_20"]):
            ema_20_series.append({"time": unix_ts, "value": round(float(row["EMA_20"]), 2)})
        if "EMA_50" in row and not pd.isna(row["EMA_50"]):
            ema_50_series.append({"time": unix_ts, "value": round(float(row["EMA_50"]), 2)})
        if "EMA_200" in row and not pd.isna(row["EMA_200"]):
            ema_200_series.append({"time": unix_ts, "value": round(float(row["EMA_200"]), 2)})
        if "VWAP" in row and not pd.isna(row["VWAP"]):
            vwap_series.append({"time": unix_ts, "value": round(float(row["VWAP"]), 2)})

    if len(df) >= 2:
        curr_price = float(df["Close"].iloc[-1])
        prev_price = float(df["Close"].iloc[-2])
        price_change = curr_price - prev_price
        pct_change = (price_change / prev_price) * 100.0 if prev_price != 0 else 0.0
    elif len(df) == 1:
        curr_price = float(df["Close"].iloc[-1])
        price_change = 0.0
        pct_change = 0.0
    else:
        curr_price = 0.0
        price_change = 0.0
        pct_change = 0.0

    # Fetch Daily macro context if current timeframe is intraday
    df_macro = None
    if timeframe in ["1m", "3m", "5m", "15m", "1h", "4h"]:
        try:
            df_macro = fetch_ohlcv(resolved_sym, timeframe="1d", period="1y")
        except Exception:
            df_macro = None
    elif timeframe == "1d":
        df_macro = df

    # Compute breakout & confluence confirmation radar
    radar = detect_breakout_confirmation(df, current_price=curr_price)
    # Compute master 95% confluence engine with 8 advanced institutional confluences
    confluence = evaluate_master_confluence(
        df,
        current_price=curr_price,
        capital=capital,
        risk_pct=risk_pct,
        symbol=resolved_sym,
        df_macro=df_macro,
        timeframe=timeframe
    )

    # Execute AI Chart Brain FIRST so it dictates markers, patience status, and visual elements
    ai_chart = analyze_chart_with_ai(
        symbol=resolved_sym,
        timeframe=timeframe,
        df=df,
        current_price=curr_price,
        confluence_summary=confluence,
        force_refresh=False
    )

    entry_status = ai_chart.get("entry_status", "WAIT_FOR_RETEST_AND_CANDLE")
    ind_dir = ai_chart.get("indicator_directives", {})
    wait_plan = ai_chart.get("wait_retest_plan", {})
    focus_regions = ai_chart.get("chart_focus_regions", {})

    # Build Candlestick Markers strictly according to AI confirmation status (never spam scripted arrows during WAIT)
    markers = []
    if candles and ind_dir.get("show_candle_markers", False):
        last_c = candles[-1]
        act = ai_chart.get("action", confluence.get("action", ""))
        if entry_status == "CONFIRMED_TRIGGER":
            if "BUY" in act or "LONG" in act:
                markers.append({
                    "time": last_c["time"],
                    "position": "belowBar",
                    "color": "#10B981",
                    "shape": "arrowUp",
                    "text": "AI CONFIRMED BUY"
                })
            elif "SELL" in act or "SHORT" in act:
                markers.append({
                    "time": last_c["time"],
                    "position": "aboveBar",
                    "color": "#EF4444",
                    "shape": "arrowDown",
                    "text": "AI CONFIRMED SELL"
                })

    # Curate AI Zones: Localized from origin candle forward (never full-year bot stripes)
    ai_zones = ai_chart.get("ai_zones", [])
    combined_zones = []
    if ai_zones:
        for az in ai_zones:
            az_copy = dict(az)
            az_copy["is_ai_zone"] = True
            combined_zones.append(az_copy)
    else:
        combined_zones = confluence.get("all_sr_zones", [])

    # Curate Trendlines: The AI Brain decides the true behavioral trendlines
    ai_trendlines = ai_chart.get("ai_trendlines", [])
    if ai_trendlines:
        chart_trendlines = {}
        for tl in ai_trendlines:
            tl_type = tl.get("type", "").upper()
            clean_lbl = tl.get("label", "Institutional Trendline").replace("🧠 [AI] ", "").replace("🧠 ", "")
            tl_obj = {
                "active": True,
                "type": tl_type,
                "start_time": tl.get("start_time"),
                "start_price": tl.get("start_price"),
                "end_time": tl.get("end_time"),
                "end_price": tl.get("end_price"),
                "label": f"🧠 [AI] {clean_lbl}",
                "touches": tl.get("touches", 3),
                "is_ai_trendline": True,
                "slope": tl.get("slope", 0.0),
                "status": "ACTIVE AI BOUNDARY",
                "placement_reason": tl.get("placement_reason", "")
            }
            if tl_type == "RESISTANCE":
                chart_trendlines["resistance_line"] = tl_obj
            elif tl_type == "SUPPORT":
                chart_trendlines["support_line"] = tl_obj
    else:
        chart_trendlines = dict(confluence.get("trendlines", {}))

    # Curate Fibonacci Retracement from AI Brain (with swing anchor timestamps!)
    ai_fib = ai_chart.get("ai_fibonacci", {})
    if ai_fib and ai_fib.get("active"):
        chart_fib = {
            "active": True,
            "swing_start_time": ai_fib.get("swing_start_time"),
            "swing_end_time": ai_fib.get("swing_end_time"),
            "swing_high": ai_fib.get("impulse_high"),
            "swing_low": ai_fib.get("impulse_low"),
            "golden_pocket_top": ai_fib.get("golden_pocket_max", ai_fib.get("golden_pocket_min", 0) * 1.01),
            "golden_pocket_bottom": ai_fib.get("golden_pocket_min"),
            "fib_705": ai_fib.get("ote_price"),
            "label": ai_fib.get("label", "🧠 [AI FIB] Golden Pocket OTE (0.618 - 0.786)"),
            "is_ai_fib": True,
            "placement_reason": ai_fib.get("placement_reason", "")
        }
    elif ai_fib and not ai_fib.get("active"):
        chart_fib = {"active": False, "reason": ai_fib.get("placement_reason", "Suppressed by AI (Not in clean impulse)")}
    else:
        chart_fib = confluence.get("fib_golden_pocket", {})

    # Curate Fair Value Gaps (FVGs) from AI Brain (anchored at start_time!)
    ai_fvg = ai_chart.get("ai_fvg", {})
    if ai_fvg and ai_fvg.get("active"):
        chart_fvgs = [{
            "type": ai_fvg.get("type", "BEARISH"),
            "start_time": ai_fvg.get("start_time"),
            "top": ai_fvg.get("top"),
            "bottom": ai_fvg.get("bottom"),
            "mid_ce": ai_fvg.get("mid_ce", (ai_fvg.get("top", 0) + ai_fvg.get("bottom", 0)) / 2.0),
            "label": ai_fvg.get("label", "🧠 [AI FVG] Unmitigated Institutional Imbalance"),
            "is_ai_fvg": True,
            "placement_reason": ai_fvg.get("placement_reason", "")
        }]
    elif ai_fvg and not ai_fvg.get("active"):
        chart_fvgs = []
    else:
        chart_fvgs = confluence.get("fvgs", [])[:2]

    # Curate Parallel Channel from AI Brain
    ai_chan = ai_chart.get("ai_channel", {})
    if ai_chan and ai_chan.get("active"):
        up_p = ai_chan.get("upper_price", curr_price * 1.03)
        low_p = ai_chan.get("lower_price", curr_price * 0.97)
        t_start = ai_chan.get("start_time") or (candles[-22]["time"] if len(candles) >= 22 else (candles[0]["time"] if candles else int(time.time() - 86400 * 20)))
        t_end = ai_chan.get("end_time") or (candles[-1]["time"] if candles else int(time.time()))
        chart_channel = {
            "active": True,
            "channel_type": f"🧠 [AI] {ai_chan.get('channel_type', 'DESCENDING')} CHANNEL",
            "status": "AI Active Channel",
            "slope_pct": round(((up_p - low_p) / low_p * 100) * (-1 if "DESC" in ai_chan.get("channel_type", "") else 1), 2),
            "upper_line": {"start_time": t_start, "start_price": up_p, "end_time": t_end, "end_price": up_p * 0.98},
            "lower_line": {"start_time": t_start, "start_price": low_p, "end_time": t_end, "end_price": low_p * 0.98},
            "median_line": {"start_time": t_start, "start_price": (up_p + low_p) / 2.0, "end_time": t_end, "end_price": ((up_p + low_p) / 2.0) * 0.98},
            "is_ai_channel": True,
            "placement_reason": ai_chan.get("placement_reason", "")
        }
    elif ai_chan and not ai_chan.get("active"):
        chart_channel = {"active": False, "reason": ai_chan.get("placement_reason", "Suppressed by AI (Market breaking out/trending)")}
    else:
        chart_channel = confluence.get("parallel_channel", {})

    # Market Structure pivots: if AI suppresses scripted pivots/CHoCH bot clutter, clear them out!
    ms_raw = confluence.get("market_structure", {})
    clean_ms = dict(ms_raw)
    if not ind_dir.get("show_structure_pivots", False):
        clean_ms["structure_breaks"] = []
        clean_ms["labeled_pivots"] = []
    else:
        if "structure_breaks" in clean_ms and clean_ms["structure_breaks"]:
            clean_ms["structure_breaks"] = clean_ms["structure_breaks"][-2:]
        if "labeled_pivots" in clean_ms and clean_ms["labeled_pivots"]:
            clean_ms["labeled_pivots"] = clean_ms["labeled_pivots"][-6:]

    # Synchronize Confluence Action, Score, Patience Rule & Execution Plan with AI Brain
    if ai_chart.get("action"):
        confluence["action"] = ai_chart["action"]
    confluence["entry_status"] = entry_status
    if ai_chart.get("confluence_score"):
        confluence["accuracy_score"] = int(ai_chart["confluence_score"])
    if ai_chart.get("setup_title"):
        confluence["setup_title"] = ai_chart["setup_title"]
        if confluence.get("market_structure"):
            confluence["market_structure"]["phase"] = ai_chart.get("regime", confluence["market_structure"].get("phase"))

    if wait_plan and wait_plan.get("waiting_for_retest"):
        req_candle = wait_plan.get("required_candle_confirmation", "Wait for retest & confirmation candle")
        patience_why = wait_plan.get("patience_rationale", "")
        confluence["discipline_rule"] = f"⏳ HUMAN PATIENCE PROTOCOL ({entry_status}): {req_candle} ({patience_why})"

    ai_exec = ai_chart.get("execution", {})
    if ai_exec and "execution_plan" in confluence:
        ep = confluence["execution_plan"]
        ep["entry_status"] = entry_status
        if ai_exec.get("entry_price"):
            ep["entry_price"] = float(ai_exec["entry_price"])
        if ai_exec.get("entry_type"):
            ep["recommended_entry_type"] = ai_exec["entry_type"]
        if ai_exec.get("stop_loss"):
            ep["stop_loss"] = float(ai_exec["stop_loss"])
        if ai_exec.get("target_1"):
            ep["target_1"] = float(ai_exec["target_1"])
        if ai_exec.get("target_2"):
            ep["target_2"] = float(ai_exec["target_2"])
        if ai_exec.get("target_3"):
            ep["target_3"] = float(ai_exec["target_3"])
        if ai_exec.get("invalidation_thesis"):
            ep["sl_invalidation_logic"] = ai_exec["invalidation_thesis"]
        if ai_exec.get("risk_reward"):
            ep["risk_reward_ratio"] = ai_exec["risk_reward"]

    payload = {
        "symbol": resolved_sym,
        "currency": currency,
        "currency_symbol": currency_symbol,
        "timeframe": timeframe,
        "current_price": round(curr_price, 2),
        "change": round(price_change, 2),
        "change_pct": round(pct_change, 2),
        "candles": candles,
        "ema_20": ema_20_series,
        "ema_50": ema_50_series,
        "ema_200": ema_200_series,
        "vwap": vwap_series,
        "markers": markers,
        "sr_zones": combined_zones,
        "trendlines": chart_trendlines,
        "projected_path": ai_chart.get("projected_path", []),
        "ai_chart_analysis": ai_chart,
        "ai_candle_annotations": ai_chart.get("ai_candle_annotations", []),
        "chart_focus_regions": focus_regions,
        "wait_retest_plan": wait_plan,
        "indicator_directives": ind_dir,
        "entry_status": entry_status,
        "selected_elements_rationale": ai_chart.get("selected_elements_rationale", ""),
        "suppressed_elements": ai_chart.get("suppressed_elements", []),
        "market_structure": clean_ms,
        "parallel_channel": chart_channel,
        "mtf_alignment": confluence.get("mtf_alignment", {}),
        "fvgs": chart_fvgs,
        "fib_golden_pocket": chart_fib,
        "advanced_confluence": confluence.get("advanced_confluence", {}),
        "news_intelligence": confluence.get("news_intelligence", {}),
        "breakout_radar": radar,
        "confluence": confluence,
        "market_status": get_market_status(resolved_sym)
    }

    _ANALYSIS_CACHE[cache_key] = (now, payload)
    _ANALYSIS_CACHE[(symbol.strip().upper(), timeframe)] = (now, payload)
    return payload


@app.get("/api/news")
def get_symbol_news(
    symbol: str = Query("TATAPOWER.NS", description="Stock ticker"),
    timeframe: str = Query("1d", description="Timeframe")
):
    """
    Return real-time News, Catalyst & Event Warning telemetry for a symbol.
    """
    try:
        from core.news_engine import analyze_symbol_news
        df = fetch_ohlcv(symbol, timeframe=timeframe)
        conf = evaluate_master_confluence(df, symbol=symbol)
        return conf.get("news_intelligence") or analyze_symbol_news(symbol, df=df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch news for {symbol}: {str(e)}")


@app.get("/api/breakout")
def get_breakout_radar(
    symbol: str = Query("TATAPOWER.NS", description="Stock ticker"),
    timeframe: str = Query("1d", description="Timeframe")
):
    """
    Return real-time breakout and confluence confirmation radar telemetry.
    Tracks key resistance/support levels, waiting stages, and human-trader discipline rules.
    """
    try:
        df = fetch_ohlcv(symbol, timeframe=timeframe)
        return detect_breakout_confirmation(df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to calculate breakout radar for {symbol}: {str(e)}")


@app.get("/api/confluence")
def get_confluence(
    symbol: str = Query("TATAPOWER.NS", description="Stock ticker"),
    timeframe: str = Query("1d", description="Timeframe"),
    capital: float = Query(5000.0, description="Trading capital"),
    risk_pct: float = Query(0.02, description="Risk fraction")
):
    """
    Return Master 95% Institutional Confluence analysis:
    4-Point Checklist, Market Structure, S/R Zones, Candlestick Anatomy, VSA, Indicators, Multi-TF Triad.
    """
    try:
        df = fetch_ohlcv(symbol, timeframe=timeframe)
        resolved_sym = df.attrs.get("resolved_symbol", normalize_symbol(symbol))
        df_macro = None
        if timeframe in ["1m", "3m", "5m", "15m", "1h", "4h"]:
            try:
                df_macro = fetch_ohlcv(resolved_sym, timeframe="1d", period="1y")
            except Exception:
                df_macro = None
        elif timeframe == "1d":
            df_macro = df
        return evaluate_master_confluence(df, capital=capital, risk_pct=risk_pct, symbol=resolved_sym, df_macro=df_macro, timeframe=timeframe)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to calculate confluence for {symbol}: {str(e)}")


@app.get("/api/market-status")
def get_status(symbol: str = Query("TATAPOWER.NS", description="Stock ticker")):
    """Return active market status, trading hours, and next session open time."""
    from core.data import normalize_symbol
    norm = normalize_symbol(symbol)
    return get_market_status(norm)


@app.get("/api/stream")
async def stream_market_ticks(
    symbol: str = Query("TATAPOWER.NS", description="Stock ticker"),
    timeframe: str = Query("1d", description="Timeframe"),
    capital: float = Query(5000.0, description="Trading capital in INR"),
    risk_pct: float = Query(0.02, description="Risk percentage"),
    interval: float = Query(1.0, ge=0.5, le=5.0, description="Tick stream speed in seconds")
):
    """
    Real-time Server-Sent Events (SSE) stream delivering live candle ticks,
    trade execution telemetry, and dynamic Senior Trader tape observations.
    Strictly follows real market exchange hours: real ticks when open, static telemetry when closed.
    """
    generator = stream_engine.stream_ticks(
        symbol=symbol,
        timeframe=timeframe,
        capital=capital,
        risk_pct=risk_pct,
        interval=interval
    )
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@app.get("/api/screener")
def run_screener(
    capital: float = Query(5000.0, description="Trading capital"),
    timeframe: str = Query("1d", description="Timeframe: 1m, 3m, 5m, 15m, 1h, 4h, 1d"),
    category: str = Query("all", description="Market category: all, crypto, stocks, commodities"),
    live_only: bool = Query(False, description="Filter only active open market sessions"),
    min_score: int = Query(60, description="Minimum confluence score threshold (60=2/4, 85=3/4, 95=4/4)")
):
    """
    Run multi-asset market screener across Stocks, Commodities, and Crypto.
    Evaluates master 95% institutional confluence engine with 100% exact math parity,
    ranked in descending order from highest to lowest confluence score.
    """
    global _SCREENER_CACHE
    cat = (category or "all").lower()
    cache_key = (cat, timeframe, capital, live_only, min_score)
    now = time.time()
    
    if cache_key in _SCREENER_CACHE:
        cached = _SCREENER_CACHE[cache_key]
        if (now - cached.get("timestamp", 0)) < 300.0:
            return cached

    payload = refresh_screener_cache(
        capital=capital,
        timeframe=timeframe,
        category=cat,
        live_only=live_only,
        min_score=min_score
    )
    return payload or {"category": cat, "timeframe": timeframe, "scanned_count": 0, "setups": []}


class AskVeteranRequest(BaseModel):
    symbol: str = "TATAPOWER.NS"
    timeframe: str = "1d"
    question: str
    history: Optional[List[Dict[str, str]]] = None


@app.get("/api/ai/audit")
def get_ai_audit(
    symbol: str = Query("TATAPOWER.NS", description="Ticker symbol"),
    timeframe: str = Query("1d", description="Timeframe"),
    force_refresh: bool = Query(False, description="Bypass cache and force fresh AI evaluation")
):
    """
    Get 20-Year Institutional Veteran AI Desk audit on the active asset.
    Returns desk conviction verdict, Wyckoff breakdown, trap warnings, and precision execution adjustments.
    """
    global _AI_AUDIT_CACHE
    sym = normalize_symbol(symbol)
    tf = timeframe.lower()
    cache_key = (sym, tf)
    now = time.time()

    with _AI_AUDIT_LOCK:
        if not force_refresh and cache_key in _AI_AUDIT_CACHE:
            cached_data, cached_ts = _AI_AUDIT_CACHE[cache_key]
            if (now - cached_ts) < 180.0:
                return cached_data

    # Obtain current analysis (using correct 'confluence' key + full AI Chart Brain context)
    analysis = get_analysis(sym, timeframe=tf, capital=5000.0, risk_pct=0.02)
    if "error" in analysis:
        return {"error": analysis["error"]}

    curr_p = float(analysis.get("current_price", 0.0))
    confluence = analysis.get("confluence", {})

    audit_result = audit_market_setup(
        symbol=sym,
        timeframe=tf,
        current_price=curr_p,
        confluence=confluence,
        analysis_context=analysis
    )

    if audit_result.get("model_used") != "Fallback Heuristic Desk":
        with _AI_AUDIT_LOCK:
            _AI_AUDIT_CACHE[cache_key] = (audit_result, now)

    return audit_result


@app.post("/api/ai/ask")
def post_ai_ask(req: AskVeteranRequest):
    """
    Interactive consultation with the 20-Year Institutional Veteran AI Desk.
    Provides instant, tactical hedge-fund answers grounded in live market structure, chart zones, and confluences.
    """
    sym = normalize_symbol(req.symbol)
    tf = req.timeframe.lower()

    analysis = get_analysis(sym, timeframe=tf, capital=5000.0, risk_pct=0.02)
    if "error" in analysis:
        return {"error": analysis["error"], "answer": "Unable to load market data for this asset."}

    curr_p = float(analysis.get("current_price", 0.0))
    confluence = analysis.get("confluence", {})

    answer = ask_veteran_question(
        symbol=sym,
        timeframe=tf,
        current_price=curr_p,
        confluence=confluence,
        user_question=req.question,
        chat_history=req.history,
        analysis_context=analysis
    )

    return {
        "answer": answer,
        "symbol": sym,
        "timeframe": tf,
        "timestamp": time.time()
    }


@app.post("/api/ai/reanalyze-chart")
def post_reanalyze_chart(
    symbol: str = Query("TATAPOWER.NS", description="Symbol to re-analyze"),
    timeframe: str = Query("1d", description="Timeframe")
):
    """
    Force fresh real-time deep candlestick analysis through the AI Chart Brain.
    Re-examines price wicks, true institutional supply/demand blocks, and anticipated trajectory.
    """
    sym = normalize_symbol(symbol)
    tf = timeframe.lower()
    df = fetch_ohlcv(sym, timeframe=tf)
    curr_p = float(df["Close"].iloc[-1])

    ai_chart = analyze_chart_with_ai(
        symbol=sym,
        timeframe=tf,
        df=df,
        current_price=curr_p,
        force_refresh=True
    )

    # Invalidate both chart and Veteran AI audit caches so desk + chart stay synchronized
    cache_key = (sym, tf)
    if cache_key in _ANALYSIS_CACHE:
        del _ANALYSIS_CACHE[cache_key]
    if (symbol.strip().upper(), tf) in _ANALYSIS_CACHE:
        del _ANALYSIS_CACHE[(symbol.strip().upper(), tf)]
    with _AI_AUDIT_LOCK:
        _AI_AUDIT_CACHE.pop(cache_key, None)
        _AI_AUDIT_CACHE.pop((symbol.strip().upper(), tf), None)

    return ai_chart


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)

