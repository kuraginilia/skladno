"""Снимки ответов и диагностики «Складно» в Chromium."""

import argparse
from pathlib import Path
import sys

from app.config import PROJECT_ROOT
from app.search import read_test_questions


NAMES = (
    "api_limit", "subscription_payment", "imp_204", "stk_422", "sync_404",
    "sync_prices", "tariff_change", "inventory_role", "inventory_api", "no_1c_integration",
)


def capture(base_url: str, output: Path) -> None:
    from playwright.sync_api import expect, sync_playwright

    questions = read_test_questions(PROJECT_ROOT / "test_questions.md")
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 1100}, device_scale_factor=2)
            for (number, question), name in zip(questions, NAMES, strict=True):
                try:
                    page.goto(base_url, wait_until="domcontentloaded")
                    expect(page.locator("#health")).to_have_class("health ready", timeout=15000)
                    page.locator("#question").fill(question)
                    with page.expect_response(
                        lambda response: response.url.endswith("/api/ask")
                        and response.request.method == "POST", timeout=65000,
                    ) as pending:
                        page.locator("#send").click()
                    response = pending.value
                    if not response.ok:
                        raise RuntimeError(f"POST /api/ask вернул HTTP {response.status}")
                    expected_status = "not_found" if number == 10 else "answered"
                    payload = response.json()
                    if payload.get("status") != expected_status:
                        raise RuntimeError(f"Ожидался {expected_status}, получен {payload.get('status')}")
                    response_class = expected_status.replace("_", "-")
                    answer = page.locator(f".turn .response.{response_class}")
                    expect(answer).to_be_visible(timeout=10000)
                    diagnostics = answer.locator("details.diagnostics")
                    diagnostics.locator(":scope > summary").click()
                    expect(diagnostics).to_have_js_property("open", True)
                    expect(diagnostics.locator(".ranking")).to_have_count(3)
                    target = output / f"{number:02d}_{name}.png"
                    answer.screenshot(path=target, animations="disabled", scale="device", timeout=15000)
                    print(f"{number:02d}/10 {target}", flush=True)
                except Exception as error:
                    raise RuntimeError(f"Вопрос № {number}: {error}") from error
        finally:
            browser.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8012")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "docs" / "screenshots" / "questions")
    args = parser.parse_args()
    try:
        capture(args.url, args.output)
    except Exception as error:
        print(f"Не удалось сохранить скриншоты. {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
