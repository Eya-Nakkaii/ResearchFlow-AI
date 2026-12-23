"""Capture a handful of README screenshots of the React frontend.

Usage:
    python scripts/take_screenshots.py [base_url]

Defaults to the local dev server (http://localhost:5173). Pass the live
demo URL instead if you want the screenshots from production:

    python scripts/take_screenshots.py https://researchflow-frontend-tjmg.onrender.com/

Requires the backend (and, for the local default, the Vite dev server)
to already be running. Uses a neutral, fictional-but-realistic public
report (scripts/fixtures/sample-public-report.txt) so no personal data
or API keys ever appear in the output images.
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5173/"
FIXTURE = Path(__file__).parent / "fixtures" / "sample-public-report.txt"
OUT_DIR = Path(__file__).parent.parent / "docs" / "screenshots"
QUESTION = "Quelle est la capacite installee d'energie solaire en Europe en 2026 ?"

DESKTOP_VIEWPORT = {"width": 1440, "height": 900}
MOBILE_VIEWPORT = {"width": 390, "height": 844}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()

        page = browser.new_page(viewport=DESKTOP_VIEWPORT)
        page.goto(BASE_URL, wait_until="networkidle", timeout=60000)
        page.screenshot(path=str(OUT_DIR / "01-home.png"))
        print("Saved 01-home.png")

        page.click('button[data-tab="document"]')
        page.wait_for_timeout(200)
        with page.expect_response(lambda r: "/documents" in r.url, timeout=60000):
            page.set_input_files('input[type="file"]', str(FIXTURE))
        page.wait_for_timeout(500)

        page.fill("#question", QUESTION)
        with page.expect_response(lambda r: "/ask" in r.url, timeout=90000):
            page.click('button[type="submit"]')
        page.wait_for_timeout(800)
        page.screenshot(path=str(OUT_DIR / "02-answer.png"), full_page=True)
        print("Saved 02-answer.png")

        page.click('header button:has-text("Mes documents")')
        page.wait_for_timeout(300)
        page.screenshot(path=str(OUT_DIR / "03-sources.png"))
        print("Saved 03-sources.png")
        page.keyboard.press("Escape")

        mobile_page = browser.new_page(viewport=MOBILE_VIEWPORT)
        mobile_page.goto(BASE_URL, wait_until="networkidle", timeout=60000)
        mobile_page.screenshot(path=str(OUT_DIR / "04-mobile.png"))
        print("Saved 04-mobile.png")

        browser.close()


if __name__ == "__main__":
    main()
