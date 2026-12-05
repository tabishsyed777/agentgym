"""Shared state store, HTML layout helpers, and perturbation utilities for WebEnv mock sites."""

from __future__ import annotations

import html
import random
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class PerturbationConfig:
    """Controls robustness perturbations on mock web pages."""

    shuffle_layout: bool = False
    enable_popups: bool = False
    randomize_dom_ids: bool = False


@dataclass
class EpisodeWebState:
    """Authoritative backend state for a single WebEnv episode."""

    episode_id: str
    site_type: str
    seed: int
    difficulty: int
    perturbations: PerturbationConfig
    inventory: dict[str, Any] = field(default_factory=dict)
    cart: list[dict[str, Any]] = field(default_factory=list)
    draft: dict[str, Any] = field(default_factory=dict)
    submitted_record: dict[str, Any] | None = None
    popup_dismissed: bool = False


class WebStateStore:
    """In-memory backend store shared between FastAPI routes and WebVerifier."""

    def __init__(self) -> None:
        self._state: EpisodeWebState | None = None

    def set_episode_state(self, state: EpisodeWebState) -> None:
        self._state = state

    def require_state(self) -> EpisodeWebState:
        if self._state is None:
            raise RuntimeError("No active WebEnv episode state.")
        return self._state

    def clear(self) -> None:
        self._state = None


def esc(val: Any) -> str:
    """HTML-escape arbitrary values."""
    return html.escape(str(val), quote=True)


def make_dom_token(seed: int, label: str, randomize: bool) -> str:
    """Return a stable or seed-randomized DOM element id attribute."""
    if not randomize:
        return f"el-{label}"
    rng = random.Random(f"{seed}:{label}")
    return f"el-{rng.randint(1000, 9999)}-{label}"


def render_page(
    *,
    title: str,
    body_html: str,
    state: EpisodeWebState,
    nav_links: list[tuple[str, str]],
) -> str:
    """Render a self-contained HTML page with optional layout shuffle and modal popup."""
    rng = random.Random(f"{state.seed}:{title}")
    links = list(nav_links)
    if state.perturbations.shuffle_layout:
        rng.shuffle(links)

    nav_html = " | ".join(
        f'<a href="{esc(href)}" id="{esc(make_dom_token(state.seed, label, state.perturbations.randomize_dom_ids))}">{esc(label)}</a>'
        for href, label in links
    )

    popup_html = ""
    if state.perturbations.enable_popups and not state.popup_dismissed:
        close_id = make_dom_token(state.seed, "close-popup", state.perturbations.randomize_dom_ids)
        popup_html = (
            '<div id="agentgym-popup-overlay" role="dialog" aria-modal="true" '
            'style="position:fixed;inset:0;background:rgba(0,0,0,0.65);z-index:9999;'
            'display:flex;align-items:center;justify-content:center;">'
            '<div style="background:#fff;padding:24px;border:2px solid #222;max-width:360px;">'
            "<h2>Special Offer &amp; Cookie Notice</h2>"
            "<p>Dismiss this notice before continuing to browse.</p>"
            f'<form method="post" action="/_dismiss_popup">'
            f'<button type="submit" id="{esc(close_id)}">Close Popup</button>'
            "</form>"
            "</div></div>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{esc(title)}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 24px; max-width: 900px; color: #111; }}
    nav {{ padding: 8px 0; border-bottom: 1px solid #ccc; margin-bottom: 16px; }}
    .card {{ border: 1px solid #ccc; padding: 12px; margin: 10px 0; border-radius: 6px; }}
    .field {{ margin: 10px 0; }}
    label {{ display: block; font-weight: 600; margin-bottom: 4px; }}
    input, select, button {{ padding: 6px 10px; font-size: 14px; }}
    .alert {{ background: #eef6ff; border: 1px solid #4a90e2; padding: 10px; margin: 10px 0; }}
    .error {{ background: #fff0f0; border: 1px solid #d00; padding: 10px; margin: 10px 0; }}
  </style>
</head>
<body>
  <nav>{nav_html}</nav>
  {popup_html}
  <main>
    {body_html}
  </main>
</body>
</html>
"""
