import asyncio
import os
import sys

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from playwright.async_api import async_playwright

ARTIFACT_DIR = r"C:\Users\HP\.gemini\antigravity\brain\f4297fde-8f77-4c02-ac0c-b30746ddf9cf"
CHART_SCREENSHOT_PATH = os.path.join(ARTIFACT_DIR, "ai_chart_analysis_verified.png")

async def run_vision_test():
    print("Starting Playwright Human-Grade AI Chart Vision Verification...")
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(viewport={"width": 1440, "height": 1080})
        page = await context.new_page()

        # Retry connect briefly in case uvicorn is still binding port 8000
        for attempt in range(10):
            try:
                await page.goto("http://localhost:8000/", wait_until="networkidle", timeout=60000)
                break
            except Exception:
                if attempt == 9:
                    raise
                await asyncio.sleep(1)

        chart_wrapper = await page.wait_for_selector("#chartCanvasWrapper", timeout=30000)
        await page.wait_for_selector("#aiChartFloatingHud", timeout=30000)
        await chart_wrapper.scroll_into_view_if_needed()

        print("Waiting for chart data and full-chart AI analysis (#chartLoader hidden)...")
        await page.wait_for_selector("#chartLoader", state="hidden", timeout=60000)
        await asyncio.sleep(3)

        hud_title = await page.inner_text("#aiHudTitle")
        hud_sub = await page.inner_text("#aiHudSub")
        hud_elements = await page.inner_text("#aiHudElements")
        print(f"HUD Title: {hud_title.encode('ascii', 'replace').decode()}")
        print(f"HUD Subtitle: {hud_sub.encode('ascii', 'replace').decode()}")
        print(f"HUD Elements: {hud_elements.encode('ascii', 'replace').decode()}")

        # Inspect AI human directives & toolbar sync
        btn_emas = await page.inner_text("#btnToggleEmas")
        btn_vwap = await page.inner_text("#btnToggleVwap")
        btn_struct = await page.inner_text("#btnToggleStructure")
        btn_chan = await page.inner_text("#btnToggleChannel")
        btn_fib = await page.inner_text("#btnToggleFib")
        btn_fvg = await page.inner_text("#btnToggleFvg")
        print(f"Toolbar Sync -> EMAs: {btn_emas} | VWAP: {btn_vwap} | Structure: {btn_struct} | Channel: {btn_chan} | Fib: {btn_fib} | FVG: {btn_fvg}".encode("ascii", "replace").decode())

        ai_meta = await page.evaluate("""() => {
            const d = window.currentData || {};
            return {
                total_bars: d.ai_chart_analysis ? d.ai_chart_analysis.total_bars_inspected : null,
                entry_status: d.entry_status,
                focus_windows: (d.chart_focus_regions && d.chart_focus_regions.analyzed_windows) ? d.chart_focus_regions.analyzed_windows.length : 0,
                wait_plan: d.wait_retest_plan,
                zones_count: (d.sr_zones || []).length,
                zones_localized: (d.sr_zones || []).every(z => !!z.start_time)
            };
        }""")
        print(f"AI Metadata Check: {ai_meta}")

        os.makedirs(ARTIFACT_DIR, exist_ok=True)
        await chart_wrapper.screenshot(path=CHART_SCREENSHOT_PATH)
        print(f"OK: Chart element screenshot captured: {CHART_SCREENSHOT_PATH}")

        await browser.close()
        print("Human-Grade AI Chart Vision Verification complete!")

if __name__ == "__main__":
    asyncio.run(run_vision_test())
