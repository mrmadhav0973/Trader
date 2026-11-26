"""
AlphaEdge AI Chart Brain - Human-Grade Full-Chart Vision & Patience Engine
Powered by Groq Cloud 120B / 27B parameter inference.

Key Human-Technician Capabilities:
1. Analyzes the COMPLETE chart history (macro swing skeleton across all bars + recent 42 detailed bars
   with wick/body/volume anatomy), deciding WHICH parts of the complete chart actually matter.
2. Enforces human patience: distinguishes between CONFIRMED_TRIGGER vs WAIT_FOR_RETEST_AND_CANDLE
   vs AT_ZONE_WAIT_CANDLE_CLOSE, specifying exact retest price zones & confirmation candle patterns.
3. Outputs localized start_time/end_time coordinates for Supply/Demand Order Blocks, FVGs, Fibonacci legs,
   and Trendlines so markups look like a real trader's chart — never full-width horizontal bot stripes.
4. Explicitly controls indicator_directives (EMAs, VWAP, Structure Pivots, Channels, Fib, FVG) so
   suppressed tools genuinely disappear from the chart canvas.
"""

import os
import json
import time
import requests
import pandas as pd
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "qwen/qwen3.8-27b")
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

# In-memory cache for AI chart analyses (symbol, timeframe) -> (timestamp, payload)
_AI_CHART_CACHE: Dict[tuple, tuple] = {}
_AI_CHART_CACHE_TTL = 480.0  # 8 minutes cache


def _call_groq_json(prompt: str, system_prompt: str, max_tokens: int = 2400) -> Optional[dict]:
    """Execute Groq chat completion with strict JSON enforcement and multi-model fallback."""
    key = os.getenv("GROQ_API_KEY", GROQ_API_KEY)
    if not key:
        return None

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json"
    }

    raw_models = [
        os.getenv("GROQ_FALLBACK_MODEL", GROQ_FALLBACK_MODEL),
        "qwen/qwen3.8-27b",
        os.getenv("GROQ_MODEL", GROQ_MODEL),
    ]
    models = list(dict.fromkeys(m for m in raw_models if m))

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]

    for model_name in models:
        try:
            payload = {
                "model": model_name,
                "messages": messages,
                "response_format": {"type": "json_object"},
                "temperature": 0.1,
                "max_tokens": max_tokens
            }
            res = requests.post(GROQ_ENDPOINT, headers=headers, json=payload, timeout=18)
            if res.status_code == 200:
                raw = res.json()["choices"][0]["message"]["content"]
                cleaned = raw.strip()
                if cleaned.startswith("```json"):
                    cleaned = cleaned[7:]
                if cleaned.startswith("```"):
                    cleaned = cleaned[3:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]
                parsed = json.loads(cleaned.strip())
                # Ensure model produced complete chart markups rather than truncated partial keys
                if isinstance(parsed, dict) and parsed.get("action") and parsed.get("ai_zones"):
                    parsed["_actual_model"] = model_name
                    return parsed
                print(f"[AI Chart Brain] Model {model_name} omitted ai_zones/partial JSON, trying next...")
            else:
                err_msg = res.text[:120].encode('ascii', 'ignore').decode('ascii')
                print(f"[AI Chart Brain] Model {model_name} HTTP {res.status_code}: {err_msg}")
        except Exception as e:
            err_str = str(e).encode('ascii', 'ignore').decode('ascii')
            print(f"[AI Chart Brain] Error calling {model_name}: {err_str}")

    return None


def _extract_macro_skeleton(df: pd.DataFrame, recent_count: int = 42, target_points: int = 24) -> List[Dict[str, Any]]:
    """
    Compresses the earlier historical chart (everything before the recent detailed window)
    into key macro swings/segments so the AI Brain sees the ENTIRE chart context
    (highs, lows, structural turning points) without overflowing the token window.
    """
    total = len(df)
    if total <= recent_count + 4:
        return []

    hist_df = df.iloc[: total - recent_count]
    n_hist = len(hist_df)
    # Partition historical window into ~target_points//2 buckets, keeping both max-high and min-low per bucket
    buckets = max(4, min(14, target_points // 2))
    step = max(1, n_hist // buckets)

    skeleton_pts: Dict[int, Dict[str, Any]] = {}
    for start in range(0, n_hist, step):
        chunk = hist_df.iloc[start : min(n_hist, start + step)]
        if chunk.empty:
            continue

        hi_idx = chunk["High"].idxmax()
        lo_idx = chunk["Low"].idxmin()

        for dt_idx, kind in [(hi_idx, "MACRO_HIGH"), (lo_idx, "MACRO_LOW")]:
            row = chunk.loc[dt_idx]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            ts = int(dt_idx.timestamp()) if hasattr(dt_idx, "timestamp") else int(time.time())
            date_str = dt_idx.strftime("%Y-%m-%d %H:%M") if hasattr(dt_idx, "strftime") else str(dt_idx)
            skeleton_pts[ts] = {
                "time": ts,
                "date": date_str,
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
                "volume": int(row["Volume"]) if "Volume" in row and not pd.isna(row["Volume"]) else 0,
                "swing_hint": kind
            }

    return [skeleton_pts[k] for k in sorted(skeleton_pts.keys())]


def _describe_candle_anatomy(row: pd.Series, avg_vol: float) -> str:
    """Concise human-readable candle character: wick dominance, rejection, or impulse body."""
    o = float(row["Open"])
    h = float(row["High"])
    l = float(row["Low"])
    c = float(row["Close"])
    v = float(row["Volume"]) if "Volume" in row and not pd.isna(row["Volume"]) else 0.0

    rng = max(1e-6, h - l)
    body = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    vol_ratio = round(v / avg_vol, 2) if avg_vol > 0 else 1.0

    tags = []
    if body / rng >= 0.65:
        tags.append("IMPULSE_BULL" if c > o else "IMPULSE_BEAR")
    elif upper_wick / rng >= 0.50:
        tags.append("UPPER_REJECTION_WICK")
    elif lower_wick / rng >= 0.50:
        tags.append("LOWER_REJECTION_WICK")
    elif body / rng <= 0.22:
        tags.append("INDECISION_DOJI")
    else:
        tags.append("BULL" if c >= o else "BEAR")

    if vol_ratio >= 1.5:
        tags.append(f"HIGH_VOL({vol_ratio}x)")
    elif vol_ratio <= 0.6:
        tags.append(f"LOW_VOL({vol_ratio}x)")

    return "|".join(tags)


def _snap_ts(target_ts: Any, valid_timestamps: List[int], default_ts: int) -> int:
    """Snap any AI-returned timestamp to the nearest genuine bar timestamp in the chart."""
    if not valid_timestamps:
        return default_ts
    try:
        t = int(target_ts)
    except (TypeError, ValueError):
        return default_ts
    if t <= 0:
        return default_ts
    return min(valid_timestamps, key=lambda x: abs(x - t))


def _ground_ai_coordinates(
    ai_data: Dict[str, Any],
    all_timestamps: List[int],
    recent_candles: List[Dict[str, Any]],
    current_price: float
) -> Dict[str, Any]:
    """
    Validates & snaps every coordinate emitted by Groq to real chart timestamps and sane bounds
    so drawings align pixel-perfectly to actual candles on any timeframe (1m..1d).
    """
    if not recent_candles or not all_timestamps:
        return ai_data

    t_last = recent_candles[-1]["time"]
    t_recent_start = recent_candles[0]["time"]
    dt_bar = (recent_candles[-1]["time"] - recent_candles[-2]["time"]) if len(recent_candles) > 1 else 86400
    if dt_bar <= 0:
        dt_bar = 86400

    # 1. Ground chart_focus_regions
    focus = ai_data.get("chart_focus_regions", {})
    if isinstance(focus, dict):
        windows = focus.get("analyzed_windows", [])
        if isinstance(windows, list):
            for w in windows:
                if isinstance(w, dict):
                    w["start_time"] = _snap_ts(w.get("start_time"), all_timestamps, t_recent_start)
                    w["end_time"] = _snap_ts(w.get("end_time"), all_timestamps, t_last)
                    if w["end_time"] <= w["start_time"]:
                        w["start_time"] = t_recent_start
                        w["end_time"] = t_last

    # 2. Ground ai_zones origin start_time so zones never stretch from t=0 across the whole year
    zones = ai_data.get("ai_zones", [])
    if isinstance(zones, list):
        default_zone_start = recent_candles[max(0, len(recent_candles) - 24)]["time"]
        for z in zones:
            if not isinstance(z, dict):
                continue
            z["start_time"] = _snap_ts(z.get("start_time"), all_timestamps, default_zone_start)
            # Keep origin slightly visible if user stays zoomed out, but never before chart start
            z["end_time"] = t_last
            if not z.get("mid_price"):
                z["mid_price"] = round((float(z.get("min_price", current_price)) + float(z.get("max_price", current_price))) / 2.0, 2)

    # 3. Ground ai_trendlines
    trendlines = ai_data.get("ai_trendlines", [])
    if isinstance(trendlines, list):
        for tl in trendlines:
            if not isinstance(tl, dict):
                continue
            tl["start_time"] = _snap_ts(tl.get("start_time"), all_timestamps, t_recent_start)
            tl["end_time"] = _snap_ts(tl.get("end_time"), all_timestamps, t_last)
            if tl["end_time"] <= tl["start_time"]:
                tl["start_time"] = t_recent_start
                tl["end_time"] = t_last

    # 4. Ground ai_fibonacci leg timestamps
    ai_fib = ai_data.get("ai_fibonacci", {})
    if isinstance(ai_fib, dict) and ai_fib.get("active"):
        ai_fib["swing_start_time"] = _snap_ts(
            ai_fib.get("swing_start_time"),
            all_timestamps,
            recent_candles[max(0, len(recent_candles) - 25)]["time"]
        )
        ai_fib["swing_end_time"] = _snap_ts(ai_fib.get("swing_end_time"), all_timestamps, t_last)
        if ai_fib["swing_end_time"] <= ai_fib["swing_start_time"]:
            ai_fib["swing_start_time"] = t_recent_start
            ai_fib["swing_end_time"] = t_last

    # 5. Ground ai_fvg origin timestamp
    ai_fvg = ai_data.get("ai_fvg", {})
    if isinstance(ai_fvg, dict) and ai_fvg.get("active"):
        ai_fvg["start_time"] = _snap_ts(
            ai_fvg.get("start_time"),
            all_timestamps,
            recent_candles[max(0, len(recent_candles) - 12)]["time"]
        )

    # 6. Ground ai_channel start/end timestamps
    ai_chan = ai_data.get("ai_channel", {})
    if isinstance(ai_chan, dict) and ai_chan.get("active"):
        ai_chan["start_time"] = _snap_ts(ai_chan.get("start_time"), all_timestamps, t_recent_start)
        ai_chan["end_time"] = _snap_ts(ai_chan.get("end_time"), all_timestamps, t_last)

    # 7. Ground ai_candle_annotations onto real candle High/Low wicks so callouts never float in empty space
    candle_by_ts = {c["time"]: c for c in recent_candles}
    anns = ai_data.get("ai_candle_annotations", [])
    if isinstance(anns, list):
        for ann in anns:
            if not isinstance(ann, dict):
                continue
            snapped_t = _snap_ts(ann.get("time"), all_timestamps, t_last)
            ann["time"] = snapped_t
            if snapped_t in candle_by_ts:
                cb = candle_by_ts[snapped_t]
                try:
                    raw_p = float(ann.get("price", cb["high"]))
                except (TypeError, ValueError):
                    raw_p = cb["high"]
                c_mid = (cb["high"] + cb["low"]) / 2.0
                ann["price"] = cb["high"] if raw_p >= c_mid else cb["low"]

    # 8. Ground wait_retest_plan & projected_path timestamps using real bar spacing dt_bar
    wait_plan = ai_data.get("wait_retest_plan", {})
    if isinstance(wait_plan, dict):
        wait_plan["watch_start_time"] = t_last - (dt_bar * 2)
        wait_plan["watch_end_time"] = t_last + (dt_bar * 6)

    proj = ai_data.get("projected_path", [])
    if isinstance(proj, list) and len(proj) >= 2:
        # Ensure step 1 is anchored at current candle, and future steps use real dt_bar spacing
        proj[0]["time"] = t_last
        if not proj[0].get("price"):
            proj[0]["price"] = round(current_price, 2)
        for idx in range(1, len(proj)):
            pt = proj[idx]
            if not isinstance(pt, dict):
                continue
            raw_t = pt.get("time")
            try:
                raw_t_int = int(raw_t)
            except (TypeError, ValueError):
                raw_t_int = 0
            # Keep future progression spaced cleanly by dt_bar if AI gave stale past timestamp or invalid jump
            if raw_t_int <= proj[idx - 1]["time"]:
                pt["time"] = proj[idx - 1]["time"] + (dt_bar * (2 if idx == 1 else 3))

    return ai_data


def analyze_chart_with_ai(
    symbol: str,
    timeframe: str,
    df: pd.DataFrame,
    current_price: float,
    confluence_summary: Optional[Dict[str, Any]] = None,
    force_refresh: bool = False
) -> Dict[str, Any]:
    """
    Analyzes the COMPLETE chart (macro skeleton + recent detailed candles with wick/volume anatomy)
    like a 20-year veteran human trader:
    - Selects WHICH parts of the complete chart are relevant vs noise (`chart_focus_regions`).
    - Enforces patience & confirmation (`entry_status`: WAIT_FOR_RETEST_AND_CANDLE vs CONFIRMED_TRIGGER).
    - Places localized, origin-anchored chart elements & controls `indicator_directives`.
    """
    global _AI_CHART_CACHE
    cache_key = (symbol.strip().upper(), timeframe.strip().lower())
    now = time.time()

    if not force_refresh and cache_key in _AI_CHART_CACHE:
        c_ts, c_data = _AI_CHART_CACHE[cache_key]
        if now - c_ts < _AI_CHART_CACHE_TTL:
            return c_data

    if df is None or len(df) < 10:
        return _build_fallback_ai_analysis(symbol, current_price)

    all_timestamps = [
        int(dt.timestamp()) if hasattr(dt, "timestamp") else int(time.time())
        for dt in df.index
    ]

    # 1. Compact Macro skeleton across ALL earlier bars of the complete chart (stays well inside token limits)
    recent_count = min(32, len(df))
    macro_skeleton = _extract_macro_skeleton(df, recent_count=recent_count, target_points=14)
    macro_lines = "\n".join(
        f"{m['time']}|{m['date']}|H:{m['high']}|L:{m['low']}|C:{m['close']}|{m['swing_hint']}"
        for m in macro_skeleton
    )

    # 2. Recent 32 detailed bars with candlestick anatomy & relative volume
    recent_df = df.tail(recent_count)
    avg_vol = float(df["Volume"].tail(30).mean()) if "Volume" in df.columns else 0.0
    candles = []
    recent_lines_list = []
    for dt, r in recent_df.iterrows():
        ts = int(dt.timestamp()) if hasattr(dt, "timestamp") else int(time.time())
        dstr = dt.strftime("%Y-%m-%d %H:%M") if hasattr(dt, "strftime") else str(dt)
        o_v = round(float(r["Open"]), 2)
        h_v = round(float(r["High"]), 2)
        l_v = round(float(r["Low"]), 2)
        c_v = round(float(r["Close"]), 2)
        v_v = int(r["Volume"]) if "Volume" in r and not pd.isna(r["Volume"]) else 0
        anat = _describe_candle_anatomy(r, avg_vol)
        candles.append({"time": ts, "date": dstr, "open": o_v, "high": h_v, "low": l_v, "close": c_v, "volume": v_v, "anatomy": anat})
        v_str = f"{round(v_v/1e6, 2)}M" if v_v >= 1e6 else f"{round(v_v/1e3, 1)}K"
        recent_lines_list.append(f"{ts}|{dstr}|O:{o_v}|H:{h_v}|L:{l_v}|C:{c_v}|V:{v_str}|{anat}")
    recent_lines = "\n".join(recent_lines_list)

    full_high = float(df["High"].max())
    full_low = float(df["Low"].min())
    recent_high = float(recent_df["High"].max())
    recent_low = float(recent_df["Low"].min())
    c_sym = df.attrs.get("currency_symbol", "₹" if ".NS" in symbol else "$")

    system_prompt = """You are a 20+ year Veteran Institutional Discretionary Trader & Master Price Action Technician.
You DO NOT analyze charts like a rigid bot script. A real human trader does ALL of the following:
1. READ THE COMPLETE CHART FIRST, THEN FOCUS: Look at the full chart history (macro swings + recent bars) and explicitly decide WHICH part(s) of the complete chart actually matter right now (e.g. a macro base + the active recent battleground), and WHICH distant/outlier phases should be ignored as noise.
2. PATIENCE — WAIT FOR RETEST & CANDLE CONFIRMATION: Never force an immediate BUY/SELL entry in mid-range or before confirmation! Check the last 3-5 candles' anatomy (`anatomy` field).
   - If price is between key zones OR has not printed a clear rejection/engulfing/absorption confirmation candle yet, set `entry_status` = "WAIT_FOR_RETEST_AND_CANDLE" (or "AT_ZONE_WAIT_CANDLE_CLOSE"), set `action` = "WAIT / RETEST SETUP", and define `wait_retest_plan` (exact watch price band + exact candlestick confirmation trigger to wait for!).
   - Only set `entry_status` = "CONFIRMED_TRIGGER" when price is BOTH at a key structural zone AND the latest candle(s) show genuine rejection wick / engulfing / breakout-retest confirmation.
3. LOCALIZED HUMAN DRAWINGS (NO BOT STRIPES): Supply exact `start_time` timestamps from the data for where each Supply/Demand Order Block, FVG, or Fibonacci swing leg ORIGINATED so drawings start on the relevant candle, not at the left edge of the year.
4. CLEAN TOOLKIT DISCIPLINE: Explicitly set `indicator_directives` (`show_emas`, `show_vwap`, `show_structure_pivots`, `show_candle_markers`) to false whenever moving averages, VWAP, or algorithmic BOS/CHoCH tags clutter pure price action. Keep ONLY the 2-3 tools genuinely useful right now.
"""

    prompt = f"""ASSET: {symbol} | TIMEFRAME: {timeframe} | TOTAL BARS ON CHART: {len(df)} | CURRENT PRICE: {c_sym}{current_price:.2f}
Complete Chart Bounds: Low {c_sym}{full_low:.2f} to High {c_sym}{full_high:.2f}
Recent 32-Bar Bounds: Low {c_sym}{recent_low:.2f} to High {c_sym}{recent_high:.2f}

COMPLETE CHART MACRO SKELETON (ts|date|H|L|C|hint):
{macro_lines}

RECENT 32 CANDLESTICKS (ts|date|O|H|L|C|V|anatomy):
{recent_lines}

Analyze the complete chart like a real veteran human trader. Respond strictly in valid JSON:
{{
  "regime": "Wyckoff Stage / Market Structure Phase",
  "action": "BUY / LONG" or "SELL / SHORT" or "WAIT / RETEST SETUP" or "WAIT / NO TRADE",
  "entry_status": "WAIT_FOR_RETEST_AND_CANDLE" or "AT_ZONE_WAIT_CANDLE_CLOSE" or "CONFIRMED_TRIGGER",
  "confluence_score": integer between 15 and 98,
  "setup_title": "Human trader setup summary (e.g. 'Bearish Retest Watch at 348-350 Supply')",
  "executive_summary": "Concise human thesis explaining current price position, latest candle behavior, and patience plan.",
  "chart_focus_regions": {{
    "summary": "1-sentence explanation of which parts of the complete {len(df)}-bar chart are being analyzed vs ignored",
    "analyzed_windows": [
      {{
        "name": "e.g. Aug-Nov Active Markdown & Base Structure",
        "start_time": integer timestamp from chart,
        "end_time": integer timestamp from chart,
        "relevance": "PRIMARY_EXECUTION_WINDOW" or "MACRO_STRUCTURAL_ANCHOR",
        "reason": "Why this exact section of the complete chart governs current order flow"
      }}
    ],
    "ignored_regions": [
      {{
        "name": "e.g. Earlier Blow-Off Peak / Mid-Year Noise",
        "reason": "Why a human trader ignores this part of the chart right now"
      }}
    ]
  }},
  "wait_retest_plan": {{
    "waiting_for_retest": boolean,
    "preferred_bias": "LONG" or "SHORT" or "NEUTRAL",
    "watch_zone_min": float,
    "watch_zone_max": float,
    "watch_zone_type": "SUPPLY_RETEST" or "DEMAND_RETEST" or "BREAKOUT_RETEST",
    "required_candle_confirmation": "Exact candle signal to wait for before clicking Buy/Sell (e.g. 'Bearish Pin Bar / Engulfing close below 346.5 after wicked test of 348-350')",
    "patience_rationale": "Why waiting for retest + candle beats jumping in now"
  }},
  "indicator_directives": {{
    "show_emas": boolean (false unless trend pullback off EMA 20/50/200 is a primary trigger),
    "show_vwap": boolean (false on higher timeframes or pure S/R setups),
    "show_structure_pivots": boolean (false to hide noisy scripted CHoCH/BOS/HH/LL tags; rely on ai_candle_annotations instead),
    "show_candle_markers": boolean (true ONLY if entry_status == CONFIRMED_TRIGGER),
    "reason": "Why these indicators were turned ON or suppressed"
  }},
  "selected_elements_rationale": "Clear explanation of WHICH tools you placed, WHERE they originate, and WHICH cluttered indicators you turned OFF.",
  "ai_zones": [
    {{
      "name": "e.g. Origin Bearish Order Block / Supply",
      "type": "SUPPLY" or "DEMAND",
      "start_time": integer timestamp of the origin candle where this zone was born,
      "min_price": float,
      "max_price": float,
      "mid_price": float,
      "touches": integer,
      "is_major": true,
      "placement_reason": "Why smart money originated orders at this candle"
    }}
  ],
  "ai_trendlines": [
    {{
      "type": "RESISTANCE" or "SUPPORT",
      "start_time": integer timestamp from chart,
      "start_price": float,
      "end_time": integer timestamp near latest candles,
      "end_price": float,
      "label": "e.g. Active Descending Supply Trendline",
      "touches": integer,
      "placement_reason": "Exact behavioral pivots connected"
    }}
  ],
  "ai_fibonacci": {{
    "active": boolean (true ONLY if retracement of a clean impulse leg aligns with current retest zone),
    "swing_start_time": integer timestamp of impulse origin,
    "swing_end_time": integer timestamp of impulse completion,
    "impulse_high": float,
    "impulse_low": float,
    "golden_pocket_min": float,
    "golden_pocket_max": float,
    "ote_price": float,
    "label": "e.g. Impulse Fib Retest (0.618-0.786)",
    "placement_reason": "Why this specific impulse leg is measured"
  }},
  "ai_fvg": {{
    "active": boolean (true ONLY if a fresh, unmitigated Fair Value Gap sits in price's path),
    "type": "BEARISH" or "BULLISH",
    "start_time": integer timestamp of the candle creating the imbalance,
    "top": float,
    "bottom": float,
    "mid_ce": float,
    "label": "e.g. Unfilled Institutional Imbalance",
    "placement_reason": "Why this gap remains a live magnet"
  }},
  "ai_channel": {{
    "active": boolean (false unless price is cleanly oscillating between two parallel trend boundaries),
    "channel_type": "DESCENDING" or "ASCENDING" or "HORIZONTAL",
    "start_time": integer timestamp,
    "end_time": integer timestamp,
    "upper_price": float,
    "lower_price": float,
    "placement_reason": "Reason for enabling or suppressing channel"
  }},
  "ai_candle_annotations": [
    {{
      "time": integer timestamp from chart,
      "price": float,
      "type": "LIQUIDITY_SWEEP" or "ORDER_BLOCK" or "BREAKOUT" or "RETEST_REJECTION" or "ABSORPTION",
      "label": "Short human label (e.g. 'Sweep Wick' or 'Supply Origin' or 'Waiting Retest Here')",
      "placement_reason": "Why a human marks this exact candle"
    }}
  ],
  "projected_path": [
    {{"step": 1, "time": integer, "price": float, "label": "Now"}},
    {{"step": 2, "time": integer, "price": float, "label": "Retest & Candle Watch"}},
    {{"step": 3, "time": integer, "price": float, "label": "Target 1"}},
    {{"step": 4, "time": integer, "price": float, "label": "Target 2"}}
  ],
  "execution": {{
    "entry_price": float,
    "entry_type": "WAIT RETEST + CANDLE" or "LIMIT RETEST" or "CONFIRMED TRIGGER",
    "stop_loss": float,
    "target_1": float,
    "target_2": float,
    "target_3": float,
    "risk_reward": "e.g. 1:2.8",
    "invalidation_thesis": "Exact candle close that invalidates this setup"
  }},
  "trapped_retail": "Who is trapped and where their stops sit",
  "liquidity_pools": "Exact liquidity targets above/below current structure",
  "suppressed_elements": [
    "List of bot/script elements suppressed to keep chart human-clean"
  ]
}}
"""

    ai_data = _call_groq_json(prompt, system_prompt, max_tokens=2800)

    if not ai_data or not isinstance(ai_data, dict) or "action" not in ai_data:
        ai_data = _build_fallback_ai_analysis(symbol, current_price, recent_high, recent_low, candles)

    # Ground every coordinate to genuine chart bars & timeframe spacing
    ai_data = _ground_ai_coordinates(ai_data, all_timestamps, candles, current_price)

    ai_data["timestamp"] = now
    ai_data["model_used"] = ai_data.pop("_actual_model", "heuristic-fallback")
    ai_data["symbol"] = symbol
    ai_data["timeframe"] = timeframe
    ai_data["total_bars_inspected"] = len(df)

    _format_ai_zones_for_chart(ai_data.get("ai_zones", []), c_sym)

    _AI_CHART_CACHE[cache_key] = (now, ai_data)
    return ai_data


def _format_ai_zones_for_chart(zones: List[Dict[str, Any]], currency_sym: str):
    """Ensure standard keys for localized human canvas overlay rendering."""
    for z in zones:
        if "mid_price" not in z or not z["mid_price"]:
            z["mid_price"] = round((float(z.get("min_price", 0)) + float(z.get("max_price", 0))) / 2.0, 2)
        z["is_ai_zone"] = True
        z["badge"] = f"🧠 [AI {z.get('type', 'ZONE')}] {z.get('name', '')} ({currency_sym}{float(z.get('mid_price', 0)):.1f})"


def _build_fallback_ai_analysis(
    symbol: str,
    current_price: float,
    recent_high: float = 0.0,
    recent_low: float = 0.0,
    candles: List[dict] = None
) -> Dict[str, Any]:
    """Human-oriented fallback enforcing retest patience & clean chart discipline."""
    if recent_high <= 0:
        recent_high = current_price * 1.05
    if recent_low <= 0:
        recent_low = current_price * 0.95

    t_now = candles[-1]["time"] if candles else int(time.time())
    dt_bar = (candles[-1]["time"] - candles[-2]["time"]) if candles and len(candles) > 1 else 86400
    if dt_bar <= 0:
        dt_bar = 86400

    t_start = candles[0]["time"] if candles else t_now - (30 * dt_bar)
    t_origin_sup = candles[max(0, len(candles) - 18)]["time"] if candles else t_start
    t_origin_dem = candles[max(0, len(candles) - 12)]["time"] if candles else t_start
    t_mid = candles[len(candles) // 2]["time"] if candles and len(candles) > 5 else t_now - (15 * dt_bar)

    is_bear = current_price < ((recent_high + recent_low) / 2.0)

    supply_min = round(current_price * (1.015 if is_bear else 1.06), 2)
    supply_max = round(supply_min * 1.012, 2)
    demand_max = round(current_price * (0.96 if is_bear else 0.985), 2)
    demand_min = round(demand_max * 0.988, 2)

    watch_min = supply_min if is_bear else demand_min
    watch_max = supply_max if is_bear else demand_max

    return {
        "regime": "Wyckoff Stage 4 Markdown" if is_bear else "Wyckoff Stage 2 Markup",
        "action": "WAIT / RETEST SETUP",
        "entry_status": "WAIT_FOR_RETEST_AND_CANDLE",
        "confluence_score": 68,
        "setup_title": f"Patience Plan: Wait Retest of {'Supply' if is_bear else 'Demand'} + Confirmation Candle",
        "executive_summary": f"Price ({current_price:.2f}) is in mid-structure; waiting patiently for retest into {watch_min:.2f}-{watch_max:.2f} with rejection candle.",
        "chart_focus_regions": {
            "summary": "Focusing exclusively on the active recent structural battleground; ignoring older parabolic outliers.",
            "analyzed_windows": [
                {
                    "name": "Active Structural Battleground",
                    "start_time": t_start,
                    "end_time": t_now,
                    "relevance": "PRIMARY_EXECUTION_WINDOW",
                    "reason": "Current supply/demand rotation and retest liquidity reside inside this window."
                }
            ],
            "ignored_regions": [
                {
                    "name": "Distant Historical Outlier Swings",
                    "reason": "Far outside immediate intraday/swing execution liquidity."
                }
            ]
        },
        "wait_retest_plan": {
            "waiting_for_retest": True,
            "preferred_bias": "SHORT" if is_bear else "LONG",
            "watch_zone_min": watch_min,
            "watch_zone_max": watch_max,
            "watch_zone_type": "SUPPLY_RETEST" if is_bear else "DEMAND_RETEST",
            "required_candle_confirmation": (
                f"Wait for pullback into {watch_min:.1f}-{watch_max:.1f} AND a Bearish Rejection Wick / Engulfing close before entering Short."
                if is_bear else
                f"Wait for dip into {watch_min:.1f}-{watch_max:.1f} AND a Bullish Hammer / Engulfing close before entering Long."
            ),
            "patience_rationale": "Avoid chasing mid-range candles; institutions fill at the origin block on confirmed wick rejection."
        },
        "indicator_directives": {
            "show_emas": False,
            "show_vwap": False,
            "show_structure_pivots": False,
            "show_candle_markers": False,
            "reason": "Suppressing lagging EMA/VWAP ribbons and scripted CHoCH clutter to prioritize raw zones, trendline, and retest candle confirmation."
        },
        "selected_elements_rationale": "Anchored origin-based Supply/Demand zones and active trendline on the recent battleground; suppressed lagging EMAs, VWAP, and old CHoCH clutter.",
        "ai_zones": [
            {
                "name": "Origin Supply Block",
                "type": "SUPPLY",
                "start_time": t_origin_sup,
                "min_price": supply_min,
                "max_price": supply_max,
                "mid_price": round((supply_min + supply_max) / 2.0, 2),
                "touches": 3,
                "is_major": True,
                "placement_reason": "Origin of recent institutional sell-side impulse."
            },
            {
                "name": "Origin Demand Base",
                "type": "DEMAND",
                "start_time": t_origin_dem,
                "min_price": demand_min,
                "max_price": demand_max,
                "mid_price": round((demand_min + demand_max) / 2.0, 2),
                "touches": 3,
                "is_major": True,
                "placement_reason": "Origin of recent institutional buyer defense."
            }
        ],
        "ai_trendlines": [
            {
                "type": "RESISTANCE" if is_bear else "SUPPORT",
                "start_time": t_start,
                "start_price": round(recent_high if is_bear else recent_low, 2),
                "end_time": t_now,
                "end_price": round(current_price * (1.015 if is_bear else 0.985), 2),
                "label": "Active Structural Trendline",
                "touches": 3,
                "placement_reason": "Connecting structural pivots framing the active setup."
            }
        ],
        "ai_fibonacci": {
            "active": False,
            "placement_reason": "Suppressed until current impulse finishes and pulls back."
        },
        "ai_fvg": {
            "active": False,
            "placement_reason": "No clean unmitigated imbalance in immediate execution path."
        },
        "ai_channel": {
            "active": False,
            "placement_reason": "Suppressed: focus on clean structural zones + retest watch."
        },
        "ai_candle_annotations": [
            {
                "time": t_mid,
                "price": round(recent_high if is_bear else recent_low, 2),
                "type": "LIQUIDITY_SWEEP",
                "label": "Sweep Pivot",
                "placement_reason": "Structural rejection wick trapping impatient breakout traders."
            }
        ],
        "projected_path": [
            {"step": 1, "time": t_now, "price": current_price, "label": "Now"},
            {"step": 2, "time": t_now + (2 * dt_bar), "price": round((watch_min + watch_max) / 2.0, 2), "label": "Retest + Candle Watch"},
            {"step": 3, "time": t_now + (5 * dt_bar), "price": round(current_price * (0.96 if is_bear else 1.04), 2), "label": "Target 1"},
            {"step": 4, "time": t_now + (8 * dt_bar), "price": round(current_price * (0.93 if is_bear else 1.07), 2), "label": "Target 2"}
        ],
        "execution": {
            "entry_price": round((watch_min + watch_max) / 2.0, 2),
            "entry_type": "WAIT RETEST + CANDLE",
            "stop_loss": round((supply_max * 1.012) if is_bear else (demand_min * 0.988), 2),
            "target_1": round(current_price * (0.96 if is_bear else 1.04), 2),
            "target_2": round(current_price * (0.93 if is_bear else 1.07), 2),
            "target_3": round(current_price * (0.90 if is_bear else 1.10), 2),
            "risk_reward": "1:2.8",
            "invalidation_thesis": "Confirmed close beyond planned watch zone invalidates setup."
        },
        "trapped_retail": "Chasers caught mid-range while waiting for structural retest.",
        "liquidity_pools": "Stops resting just beyond origin swing wicks.",
        "suppressed_elements": ["EMA 20/50/200 Ribbons", "VWAP", "Old CHoCH/BOS Script Tags", "Full-Width Static Fib"]
    }
