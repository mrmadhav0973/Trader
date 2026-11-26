"""
AlphaEdge 20-Year Institutional Veteran AI Desk Engine
Powered by high-throughput Groq Cloud inference (Qwen 27B / GPT-OSS 120B).
Encodes two decades of institutional proprietary desk trading disciplines:
Richard Wyckoff, Stan Weinstein, Dow Theory, ICT/SMC Liquidity, VSA & Paul Tudor Jones Risk Defense.
"""

import os
import json
import time
import requests
from typing import Any, Dict, List, Optional, Tuple
from dotenv import load_dotenv

# Load local environment configuration
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "qwen/qwen3.8-27b")
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

VETERAN_SYSTEM_PROMPT = """You are the Senior Chief Market Strategist and Proprietary Trading Desk Head with over 20 years of real-world hedge fund trading experience across global equities, crypto, forex, and derivatives. You have traded through the 2000 Dot-Com crash, the 2008 Global Financial Crisis, the 2020 crash, and multiple bull/bear cycles.

Your core disciplines:
1. CAPITAL PRESERVATION FIRST (Paul Tudor Jones rule): "Defense is 10x more important than offense. Losers average losers." You never risk more than 1-2% of capital and demand asymmetric Risk-to-Reward (>= 1:2.0).
2. WYCKOFF MARKET CYCLE: Accurately diagnose Accumulation (Springs, Tests), Stage 2 Markup, Distribution (Upthrusts/UTAD), and Stage 4 Markdown. Never buy blindly into Stage 4 markdown.
3. PATIENCE — WAIT FOR RETEST & CANDLE CONFIRMATION: Respect `entry_status` from the AI Chart Brain. When price is in mid-range or awaiting retest, insist on waiting for the exact pullback zone and a confirming rejection/engulfing candle before entry.
4. ICT & SMC LIQUIDITY MAP: Identify where retail stops are resting (liquidity pools), Fair Value Gaps (FVG) awaiting rebalance, and whether recent swings were institutional stop sweeps.
5. VOLUME SPREAD ANALYSIS (VSA) & CVD: Breakouts without delta/volume expansion are institutional traps. Look for absorption wicks where smart money absorbs panic sellers or chasing buyers.
6. DOW MARKET STRUCTURE & CATALYSTS: Respect HH/HL vs LH/LL, BOS/CHoCH breaks, and macro/news conflicts.

Your personality:
- Razor-sharp authority, calmness, and brutal honesty grounded strictly in the live numbers provided.
- Never claim data is missing or zero when telemetry numbers are present in the briefing.
- Cite actual price levels, zones, recent candle behavior, and risk rules directly.
"""


def _call_groq_api(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 1800,
    json_mode: bool = False,
    required_keys: Optional[List[str]] = None
) -> Tuple[Optional[str], str]:
    """Execute Groq chat completion with deduplicated model fallback and actual model tracking."""
    key = os.getenv("GROQ_API_KEY", GROQ_API_KEY)
    if not key:
        return None, "Heuristic Fallback"

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json"
    }

    # Split Groq quota cleanly: Veteran Desk prefers 120B (Chart Brain uses Qwen 27B first)
    raw_models = [
        os.getenv("GROQ_MODEL", GROQ_MODEL),
        os.getenv("GROQ_FALLBACK_MODEL", GROQ_FALLBACK_MODEL),
        "qwen/qwen3.8-27b",
    ]
    models_to_try = list(dict.fromkeys(m for m in raw_models if m))

    for model_name in models_to_try:
        try:
            payload = {
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}

            res = requests.post(GROQ_ENDPOINT, headers=headers, json=payload, timeout=22)
            if res.status_code == 200:
                content = res.json()["choices"][0]["message"]["content"]
                if not content or not content.strip():
                    continue
                if json_mode and required_keys:
                    try:
                        cleaned = _strip_code_fences(content)
                        parsed_check = json.loads(cleaned)
                        if not isinstance(parsed_check, dict) or any(k not in parsed_check for k in required_keys):
                            print(f"[Groq AI Desk] Model {model_name} omitted required keys, trying fallback...")
                            continue
                    except Exception:
                        print(f"[Groq AI Desk] Model {model_name} emitted invalid JSON, trying fallback...")
                        continue
                return content, model_name
            else:
                err_snippet = res.text[:150].encode('ascii', 'ignore').decode('ascii')
                print(f"[Groq AI Desk] Model {model_name} returned HTTP {res.status_code}: {err_snippet}")
        except Exception as e:
            err_msg = str(e).encode('ascii', 'ignore').decode('ascii')
            print(f"[Groq AI Desk] Error calling {model_name}: {err_msg}")

    return None, "Heuristic Fallback"


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    if cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def format_institutional_telemetry(
    symbol: str,
    timeframe: str,
    current_price: float,
    confluence: Dict[str, Any],
    analysis_context: Optional[Dict[str, Any]] = None
) -> str:
    """
    Format live quantitative telemetry, candlestick anatomy, and AI Chart Brain context
    into an accurate briefing for the 20-Year Veteran AI Strategist.
    """
    ctx = analysis_context or {}
    c_sym = ctx.get("currency_symbol") or ("₹" if (".NS" in symbol or ".BO" in symbol or "^NSE" in symbol) else "$")

    ms = confluence.get("market_structure", {})
    labeled_pivots = ms.get("labeled_pivots") or ms.get("pivots") or []
    struct_breaks = ms.get("structure_breaks") or ms.get("breaks") or []

    # Prefer AI-curated zones/trendlines/fvgs/fib from payload when available
    sr_zones = ctx.get("sr_zones") or confluence.get("all_sr_zones") or confluence.get("sr_zones") or []
    trendlines = ctx.get("trendlines") or confluence.get("trendlines") or {}
    res_line = trendlines.get("resistance_line")
    supp_line = trendlines.get("support_line")
    channel = ctx.get("parallel_channel") or confluence.get("parallel_channel") or {}

    c_vsa = confluence.get("candlestick_and_vsa", {})
    cvd = confluence.get("cvd", {})
    ttm = confluence.get("ttm_squeeze", {})
    fib = ctx.get("fib_golden_pocket") or confluence.get("fib_golden_pocket") or {}
    fvgs = ctx.get("fvgs") if ctx.get("fvgs") is not None else confluence.get("fvgs", [])
    rs = confluence.get("relative_strength", {})
    vix = confluence.get("vix_regime") or confluence.get("vix") or {}
    news = confluence.get("news_intelligence", {})
    ep = confluence.get("execution_plan", {})

    ai_chart = ctx.get("ai_chart_analysis", {})
    entry_status = ctx.get("entry_status") or ai_chart.get("entry_status") or confluence.get("entry_status", "WAIT_FOR_RETEST_AND_CANDLE")
    wait_plan = ctx.get("wait_retest_plan") or ai_chart.get("wait_retest_plan") or {}
    focus_reg = ctx.get("chart_focus_regions") or ai_chart.get("chart_focus_regions") or {}

    recent_pivots_str = ", ".join(
        [f"{p.get('label') or p.get('type')}: {c_sym}{p.get('price')}" for p in labeled_pivots[-6:]]
    ) if labeled_pivots else "None"

    recent_breaks_str = ", ".join(
        [f"{b.get('label') or b.get('type')}: {c_sym}{b.get('level') or b.get('price')}" for b in struct_breaks[-4:]]
    ) if struct_breaks else "None"

    zone_parts = []
    for z in sr_zones[:4]:
        if isinstance(z, dict):
            z_type = z.get("type", "ZONE")
            z_name = z.get("name", "")
            z_min = z.get("min_price")
            z_max = z.get("max_price")
            z_mid = z.get("mid_price") or z.get("price")
            rng = f"{c_sym}{z_min}-{c_sym}{z_max}" if (z_min and z_max) else f"{c_sym}{z_mid}"
            label_tag = f"{z_type} ({z_name}) @ {rng}" if z_name else f"{z_type} @ {rng}"
            zone_parts.append(label_tag)
        else:
            zone_parts.append(f"{c_sym}{z}")
    zones_str = "; ".join(zone_parts) if zone_parts else "None"

    # Last 6 candles compact OHLCV tape
    raw_candles = ctx.get("candles", [])
    candle_tape = ", ".join(
        [f"[O:{c.get('open')} H:{c.get('high')} L:{c.get('low')} C:{c.get('close')} V:{c.get('volume')}]" for c in raw_candles[-6:]]
    ) if raw_candles else "Unavailable"

    fvg_desc = "None active"
    if fvgs:
        f0 = fvgs[0]
        fvg_desc = f"{len(fvgs)} Active ({f0.get('type')} {c_sym}{f0.get('bottom')}-{c_sym}{f0.get('top')}, CE: {c_sym}{f0.get('mid_ce')})"

    fib_desc = fib.get("detail") or fib.get("status") or ("Active" if fib.get("active") else "Suppressed / Inactive")
    if fib.get("active") and fib.get("golden_pocket_bottom") and fib.get("golden_pocket_top"):
        fib_desc = f"Active Golden Pocket {c_sym}{fib.get('golden_pocket_bottom')}-{c_sym}{fib.get('golden_pocket_top')} (OTE: {c_sym}{fib.get('fib_705')})"

    liq_trap = c_vsa.get("liquidity_trap", {})
    trap_desc = liq_trap.get("detail", "None detected") if isinstance(liq_trap, dict) and liq_trap.get("active") else "No immediate fakeout trap flagged"

    news_conflict = "YES - CRITICAL CONFLICT!" if news.get("warning_level") == "CRITICAL_CONFLICT" else (news.get("warning_level", "CLEAR"))
    wait_summary = (
        f"Status: {entry_status} | Watch Band: {c_sym}{wait_plan.get('watch_zone_min')}-{c_sym}{wait_plan.get('watch_zone_max')} ({wait_plan.get('watch_zone_type')}) | Trigger Needed: {wait_plan.get('required_candle_confirmation')}"
        if wait_plan else f"Status: {entry_status}"
    )

    summary = f"""=== INSTITUTIONAL TELEMETRY BRIEFING ===
Symbol: {symbol} | Timeframe: {timeframe} | Current Price: {c_sym}{current_price:.2f}
Market Regime: {ai_chart.get('regime') or ms.get('phase', 'Unknown')} | Dow Trend: {ms.get('dow_trend', 'Unknown')} (Bias: {ms.get('bias', 'Neutral')})
Latest BOS: {ms.get('bos', 'None')} | Latest CHoCH: {ms.get('choch', 'None')} | S-R Flip: {ms.get('sr_flip', 'None')}
Recent Dow Pivots: {recent_pivots_str}
Structural Breaks: {recent_breaks_str}
Recent 6 Candles Tape: {candle_tape}

Key Zones: {zones_str}
Resistance Trendline: {f"Active ({res_line.get('touches')}x, {res_line.get('start_price')} -> {res_line.get('end_price')})" if res_line and res_line.get('active') else "No active resistance trendline"}
Support Trendline: {f"Active ({supp_line.get('touches')}x, {supp_line.get('start_price')} -> {supp_line.get('end_price')})" if supp_line and supp_line.get('active') else "No active support trendline"}
Parallel Channel: {f"Active ({channel.get('channel_type')}, slope {channel.get('slope_pct', 0)}%)" if channel and channel.get('active') else "Suppressed / Inactive"}

Candlestick Anatomy: {c_vsa.get('candle_name', 'Normal Bar')} — {c_vsa.get('candle_psychology', '')}
VSA Volume Verdict: {c_vsa.get('vsa_verdict', 'Normal Volume')} (Vol Ratio: {c_vsa.get('volume_ratio', 1.0)}x)
Algorithmic Liquidity Trap Check: {trap_desc}
Cumulative Volume Delta (CVD): {cvd.get('divergence', 'In Sync')} | Trend: {cvd.get('latest_cvd_trend', 'Neutral')}
TTM Squeeze: {ttm.get('detail', 'Normal Volatility')}
Fair Value Gaps (FVG): {fvg_desc}
Fibonacci Golden Pocket: {fib_desc}
Relative Strength: {rs.get('detail', 'In line with benchmark')}
Volatility / India VIX: {vix.get('regime', 'Optimal Volatility')} ({vix.get('vix_value', 'N/A')})

News & Catalyst Sentiment: {news.get('sentiment_label', 'Neutral')} (Score: {news.get('sentiment_score', 0)}) | Warning: {news.get('warning_title', 'Clear Horizon')} | Conflict: {news_conflict}

AI Chart Brain Focus: {focus_reg.get('summary', 'Active structural battleground')}
AI Chart Patience & Retest Plan: {wait_summary}
4-Pillar Confluence & AI Action: {confluence.get('action', 'WAIT / RETEST SETUP')} ({confluence.get('accuracy_score', 0)}% Score)
Planned Entry: {c_sym}{ep.get('entry_price', current_price)} ({ep.get('recommended_entry_type', 'WAIT RETEST + CANDLE')}) | Anti-Hunt Buffer: {ep.get('anti_hunt_buffer', 0)}
Planned Stop Loss: {c_sym}{ep.get('stop_loss', 0)} | Targets: TP1 {c_sym}{ep.get('target_1', 0)}, TP2 {c_sym}{ep.get('target_2', 0)}, TP3 {c_sym}{ep.get('target_3', 0)}
Risk-to-Reward: {ep.get('risk_reward_ratio', '1:2.0')} | ADR Feasibility: {ep.get('adr_feasibility', 'Standard')}
========================================"""
    return summary


def audit_market_setup(
    symbol: str,
    timeframe: str,
    current_price: float,
    confluence: Dict[str, Any],
    analysis_context: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Run an institutional desk audit on the current asset setup.
    Returns structured verdict, veteran rationale, trap warnings, and precision execution adjustments.
    """
    telemetry = format_institutional_telemetry(symbol, timeframe, current_price, confluence, analysis_context)
    ctx = analysis_context or {}
    c_sym = ctx.get("currency_symbol") or ("₹" if (".NS" in symbol or ".BO" in symbol or "^NSE" in symbol) else "$")

    prompt = f"""{telemetry}

As the Chief Market Strategist with 20 years of institutional experience, review this exact live telemetry and issue your proprietary desk audit.
Cite the actual price levels, zones, candle behavior, and patience rules from the briefing above.

You MUST respond strictly in valid JSON matching this schema:
{{
  "desk_verdict": "HIGH_CONVICTION_EXECUTION" | "CAUTION_WAIT_FOR_RETEST" | "HARD_PASS_INSTITUTIONAL_TRAP",
  "verdict_badge": "🟢 HIGH CONVICTION" | "🟡 CAUTION / RETEST" | "🔴 INSTITUTIONAL TRAP",
  "conviction_score": integer between 0 and 100,
  "verdict_headline": "One sharp, authoritative sentence summarizing your judgment with key price levels",
  "veteran_rationale": [
    "3 to 4 crisp bullet points detailing Wyckoff cycle, exact Dow/BOS structure, VSA/CVD flow, and why impatient retail gets trapped here."
  ],
  "institutional_trap_warning": "Explicit description of where retail stop-losses are clustered, trapped buyers/sellers, or overhead supply traps with exact prices.",
  "precision_execution": {{
    "optimal_entry": "Exact recommended price ({c_sym}...) and required candle confirmation trigger",
    "smart_stop_loss": "Exact price ({c_sym}...) with anti-hunt structural invalidation reasoning",
    "target_projection": "TP1 / TP2 / TP3 levels ({c_sym}...) and scaling rule",
    "risk_rule": "Strict capital allocation, patience rule, and breakeven trail plan"
  }}
}}
Respond ONLY with the JSON object."""

    messages = [
        {"role": "system", "content": VETERAN_SYSTEM_PROMPT},
        {"role": "user", "content": prompt}
    ]

    raw_response, model_used = _call_groq_api(
        messages,
        temperature=0.1,
        max_tokens=1800,
        json_mode=True,
        required_keys=["desk_verdict", "verdict_headline", "veteran_rationale", "precision_execution"]
    )

    ep = confluence.get("execution_plan", {})
    c_vsa = confluence.get("candlestick_and_vsa", {})
    ms = confluence.get("market_structure", {})

    if raw_response:
        try:
            parsed = json.loads(_strip_code_fences(raw_response))
            # Normalize & ensure every expected field exists safely
            parsed.setdefault("desk_verdict", "CAUTION_WAIT_FOR_RETEST")
            if "verdict_badge" not in parsed:
                v = parsed["desk_verdict"]
                parsed["verdict_badge"] = (
                    "🟢 HIGH CONVICTION" if v == "HIGH_CONVICTION_EXECUTION"
                    else ("🔴 INSTITUTIONAL TRAP" if v == "HARD_PASS_INSTITUTIONAL_TRAP" else "🟡 CAUTION / RETEST")
                )
            parsed.setdefault("conviction_score", int(confluence.get("accuracy_score", 70)))
            parsed.setdefault("verdict_headline", f"{symbol} Desk Review Complete")
            if not isinstance(parsed.get("veteran_rationale"), list) or not parsed["veteran_rationale"]:
                parsed["veteran_rationale"] = [f"Market phase: {ms.get('phase', 'Structure Review')}."]
            parsed.setdefault("institutional_trap_warning", "Watch for liquidity stop sweeps around primary swing boundaries.")
            pe = parsed.get("precision_execution")
            if not isinstance(pe, dict):
                pe = {}
            pe.setdefault("optimal_entry", f"{c_sym}{ep.get('entry_price', current_price)} ({ep.get('recommended_entry_type', 'WAIT RETEST')})")
            pe.setdefault("smart_stop_loss", f"{c_sym}{ep.get('stop_loss', 0)}")
            pe.setdefault("target_projection", f"TP1: {c_sym}{ep.get('target_1', 0)} | TP2: {c_sym}{ep.get('target_2', 0)}")
            pe.setdefault("risk_rule", "Cap risk at 1-2% and move SL to breakeven at TP1.")
            parsed["precision_execution"] = pe
            parsed["timestamp"] = time.time()
            parsed["model_used"] = model_used
            return parsed
        except Exception as e:
            safe_msg = str(e).encode('ascii', 'ignore').decode('ascii')
            print(f"[Groq AI Desk] Error parsing JSON output: {safe_msg}")

    # Rich grounded heuristic fallback (only if Groq is completely unreachable)
    return {
        "desk_verdict": "CAUTION_WAIT_FOR_RETEST",
        "verdict_badge": "🟡 CAUTION / RETEST",
        "conviction_score": int(confluence.get("accuracy_score", 70)),
        "verdict_headline": f"{ms.get('phase', 'Structure')} near {c_sym}{current_price:.2f} — prioritize confirmation over chasing.",
        "veteran_rationale": [
            f"Market cycle: {ms.get('phase', 'Consolidation')} with Dow bias {ms.get('bias', 'Neutral')}.",
            f"Candlestick & VSA: {c_vsa.get('candle_name', 'Bar')} — {c_vsa.get('vsa_verdict', 'Normal participation')}.",
            f"Execution plan targets {ep.get('risk_reward_ratio', '1:2.0')} R:R with disciplined invalidation."
        ],
        "institutional_trap_warning": c_vsa.get("liquidity_trap", {}).get("detail") if isinstance(c_vsa.get("liquidity_trap"), dict) and c_vsa.get("liquidity_trap", {}).get("active") else "Watch for stop sweeps around recent swing highs/lows before high-volume follow-through.",
        "precision_execution": {
            "optimal_entry": f"{c_sym}{ep.get('entry_price', current_price)} ({ep.get('recommended_entry_type', 'WAIT RETEST + CANDLE')})",
            "smart_stop_loss": f"{c_sym}{ep.get('stop_loss', 0)} (Buffer: {c_sym}{ep.get('anti_hunt_buffer', 0)})",
            "target_projection": f"TP1: {c_sym}{ep.get('target_1', 0)} | TP2: {c_sym}{ep.get('target_2', 0)}",
            "risk_rule": "Wait for candle confirmation inside the retest zone. Risk <= 1.5% capital and move SL to breakeven at TP1."
        },
        "timestamp": time.time(),
        "model_used": "Fallback Heuristic Desk"
    }


def ask_veteran_question(
    symbol: str,
    timeframe: str,
    current_price: float,
    confluence: Dict[str, Any],
    user_question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    analysis_context: Optional[Dict[str, Any]] = None
) -> str:
    """
    Interactive Q&A with the 20-year veteran desk head.
    Grounded in live market structure, AI Chart Brain zones, and confluence telemetry.
    """
    telemetry = format_institutional_telemetry(symbol, timeframe, current_price, confluence, analysis_context)

    system_prompt = VETERAN_SYSTEM_PROMPT + f"""

CURRENT LIVE ASSET CONTEXT:
{telemetry}
Answer the user's specific question directly, professionally, and authoritatively as a 20-year veteran trader.
Reference exact prices, zones, candle patterns, and risk levels from the briefing above.
Be concise (2 to 4 short paragraphs maximum)."""

    messages = [{"role": "system", "content": system_prompt}]
    if chat_history:
        for m in chat_history[-6:]:
            messages.append(m)

    messages.append({"role": "user", "content": user_question})

    response, _ = _call_groq_api(messages, temperature=0.3, max_tokens=700)
    return response or "The desk is temporarily unable to reach the inference engine. Please retry your query shortly."
