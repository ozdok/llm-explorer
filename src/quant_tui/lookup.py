"""Tailored browser lookup helper for component quantization sensitivity."""

from __future__ import annotations

import os
import subprocess
import urllib.parse
import webbrowser


def build_sensitivity_search_url(model_name: str, component_label: str) -> str:
    """Build a Google search URL tailored to a model + component pair."""
    clean_model = model_name.strip().replace("_", " ")
    clean_comp = component_label.replace("global: ", "").replace("/", " ").replace("_", " ")
    query = f'"{clean_model}" {clean_comp} quantization sensitivity'
    return f"https://www.google.com/search?q={urllib.parse.quote_plus(query)}"


def _is_headless() -> bool:
    return not (
        os.environ.get("DISPLAY")
        or os.environ.get("WAYLAND_DISPLAY")
        or os.environ.get("WSL_DISTRO_NAME")
    )


def _try_copy_clipboard(text: str) -> bool:
    for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["clip.exe"]):
        try:
            proc = subprocess.run(cmd, input=text.encode("utf-8"), capture_output=True, timeout=2)
            if proc.returncode == 0:
                return True
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            continue
    return False


def open_sensitivity_search(model_name: str, component_label: str) -> tuple[bool, str]:
    """Open the tailored search URL or fall back to clipboard / returning the URL.

    Returns (opened_browser, url).
    """
    url = build_sensitivity_search_url(model_name, component_label)
    if _is_headless():
        _try_copy_clipboard(url)
        return False, url
    try:
        opened = bool(webbrowser.open(url, new=2))
    except Exception:
        opened = False
    if not opened:
        _try_copy_clipboard(url)
    return opened, url
