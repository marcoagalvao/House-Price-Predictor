"""Keep-alive and health verification script for the live Streamlit Cloud deployment."""

from __future__ import annotations

import os
import re
import sys
import time
from playwright.sync_api import sync_playwright

APP_URL = os.environ.get(
    "STREAMLIT_APP_URL",
    "https://house-price-predictor-marcoagalvao.streamlit.app/",
)
EXPECTED_TEXT = os.environ.get("STREAMLIT_EXPECTED_TEXT", "Ames Valuation Studio")
BOOT_TIMEOUT_SECONDS = int(os.environ.get("STREAMLIT_BOOT_TIMEOUT", "120"))


def _find_and_click_wake_button(page) -> bool:
    """Click Streamlit Cloud's sleep recovery button if present on page or inside frames."""
    wake_pattern = re.compile(r"yes,\s*get this app back up|get this app back up", re.I)
    for frame in [page.main_frame, *page.frames]:
        try:
            btn = frame.get_by_role("button", name=wake_pattern)
            if btn.count() > 0 and btn.first.is_visible():
                print("App em modo de descanso detectado. Clicando no botão para acordar...")
                btn.first.click()
                return True
        except Exception:
            continue
    return False


def _app_ready(page) -> tuple[bool, bool]:
    """Return (has_expected_content, has_streamlit_exception) across page and iframes."""
    has_expected = False
    has_exception = False
    for frame in [page.main_frame, *page.frames]:
        try:
            if frame.get_by_text(EXPECTED_TEXT, exact=False).count() > 0:
                has_expected = True
            if frame.locator("[data-testid='stException']").count() > 0:
                has_exception = True
        except Exception:
            continue
    return has_expected, has_exception


def main() -> int:
    print(f"Verificando app em: {APP_URL}")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()

        page.goto(APP_URL, wait_until="domcontentloaded", timeout=60_000)

        woke_up = False
        deadline = time.monotonic() + BOOT_TIMEOUT_SECONDS

        while time.monotonic() < deadline:
            ready, has_exc = _app_ready(page)
            if has_exc:
                print("ERRO: Exceção Streamlit detectada na página em produção!")
                browser.close()
                return 1
            if ready:
                # Mantém a sessão WebSocket aberta brevemente para registrar visita ativa
                time.sleep(8)
                status = "acordado e verificado" if woke_up else "ativo e verificado"
                print(f"Sucesso: '{EXPECTED_TEXT}' {status} em {APP_URL}")
                browser.close()
                return 0

            if not woke_up and _find_and_click_wake_button(page):
                woke_up = True

            time.sleep(3)

        print(
            f"ERRO: Tempo limite ({BOOT_TIMEOUT_SECONDS}s) excedido aguardando '{EXPECTED_TEXT}'."
        )
        print("Título da página atual:", page.title())
        browser.close()
        return 1


if __name__ == "__main__":
    sys.exit(main())
