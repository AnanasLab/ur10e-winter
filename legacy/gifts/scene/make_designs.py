"""Regenerate the six packaging templates with a local Chromium canvas."""

from pathlib import Path
import base64
from playwright.sync_api import sync_playwright

here = Path(__file__).parent
with sync_playwright() as pw:
    browser = pw.chromium.launch(headless=True)
    page = browser.new_page()
    page.add_script_tag(content=(here / "designs.js").read_text())
    for index, form in enumerate(("fold", "window", "hex", "oval", "fir", "star")):
        for style in ["plain", *range(5)]:
            data = page.evaluate(
                "([index,style]) => decoration(index,style)", [index, style]
            )
            (here / "paper" / f"{form}-{style}.png").write_bytes(
                base64.b64decode(data.split(",")[1])
            )
    browser.close()
