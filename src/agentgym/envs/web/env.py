"""WebEnv: Playwright-driven local FastAPI web interaction environment."""

from __future__ import annotations

import asyncio
import contextlib
import socket
from typing import Any
from urllib.parse import urljoin, urlparse

import uvicorn
from playwright.async_api import (
    Browser,
    BrowserContext,
    Page,
    Playwright,
    async_playwright,
)
from playwright.async_api import (
    Error as PlaywrightError,
)

from agentgym.core.env import BaseAgentEnv
from agentgym.core.trajectory import TrajectoryLogger
from agentgym.core.types import RewardConfig, Task, ToolCall
from agentgym.envs.web.apps import create_web_app
from agentgym.envs.web.apps.common import EpisodeWebState, PerturbationConfig, WebStateStore
from agentgym.envs.web.dom import capture_screenshot_b64, serialize_page
from agentgym.envs.web.generator import WebGenerator, WebSiteType
from agentgym.envs.web.verifier import WebVerifier


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class WebEnv(BaseAgentEnv):
    """RL environment for browser/computer use on self-contained FastAPI mock sites."""

    def __init__(
        self,
        *,
        difficulty: int = 1,
        site_type: WebSiteType = "mixed",
        perturbations: PerturbationConfig | None = None,
        include_screenshot: bool = False,
        max_steps: int | None = None,
        max_obs_chars: int = 8000,
        reward_config: RewardConfig | None = None,
        logger: TrajectoryLogger | None = None,
        headless: bool = True,
        render_mode: str | None = None,
    ) -> None:
        generator = WebGenerator(site_type=site_type, perturbations=perturbations)
        verifier = WebVerifier()
        super().__init__(
            generator=generator,
            verifier=verifier,
            difficulty=difficulty,
            max_steps=max_steps,
            max_obs_chars=max_obs_chars,
            reward_config=reward_config,
            logger=logger,
            verify_on_truncate=False,
            render_mode=render_mode,
        )
        self.include_screenshot = include_screenshot
        self.headless = headless

        self._store = WebStateStore()
        self._app = create_web_app(self._store)
        self._port: int | None = None
        self._uvicorn_server: uvicorn.Server | None = None
        self._server_task: asyncio.Task[None] | None = None

        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._last_screenshot_b64: str | None = None

    @property
    def base_url(self) -> str:
        if self._port is None:
            raise RuntimeError("WebEnv server has not been started.")
        return f"http://127.0.0.1:{self._port}"

    async def _ensure_runtime(self) -> None:
        if self._server_task is None:
            port = _find_free_port()
            config = uvicorn.Config(
                self._app,
                host="127.0.0.1",
                port=port,
                log_level="warning",
                access_log=False,
            )
            server = uvicorn.Server(config)
            self._port = port
            self._uvicorn_server = server
            self._server_task = asyncio.create_task(server.serve())
            # Wait until server binds and starts serving
            for _ in range(100):
                if server.started:
                    break
                await asyncio.sleep(0.02)

        if self._browser is None:
            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(headless=self.headless)

    async def _setup_episode(self, task: Task) -> str:
        await self._ensure_runtime()
        assert self._browser is not None

        gt = task.ground_truth
        pert_dict = gt["perturbations"]
        pert = PerturbationConfig(
            shuffle_layout=bool(pert_dict["shuffle_layout"]),
            enable_popups=bool(pert_dict["enable_popups"]),
            randomize_dom_ids=bool(pert_dict["randomize_dom_ids"]),
        )
        ep_state = EpisodeWebState(
            episode_id=self._episode_id or task.task_id,
            site_type=str(gt["site_type"]),
            seed=task.seed,
            difficulty=task.difficulty,
            perturbations=pert,
            inventory=dict(gt["inventory"]),
        )
        self._store.set_episode_state(ep_state)

        self._context = await self._browser.new_context(viewport={"width": 1024, "height": 768})
        self._page = await self._context.new_page()
        start_path = str(task.public_metadata["start_path"])
        await self._page.goto(f"{self.base_url}{start_path}", wait_until="domcontentloaded")
        return await self._render_dom_and_screenshot()

    async def _render_dom_and_screenshot(self) -> str:
        assert self._page is not None
        dom_text = await serialize_page(self._page)
        if self.include_screenshot:
            self._last_screenshot_b64 = await capture_screenshot_b64(self._page)
        else:
            self._last_screenshot_b64 = None
        return dom_text

    async def _execute_tool(self, call: ToolCall, task: Task) -> tuple[str, bool]:
        if self._page is None:
            raise RuntimeError("WebEnv browser page is not active.")
        page = self._page

        if call.tool == "submit":
            return "Submitted web task for authoritative backend verification.", True

        try:
            if call.tool == "click":
                el_id = int(call.args["id"])
                locator = page.locator(f'[data-agentgym-id="{el_id}"]').first
                if await locator.count() == 0:
                    return (
                        f"click error: no element with id={el_id}.\n\n{await self._render_dom_and_screenshot()}",
                        False,
                    )
                blocked = await locator.evaluate(
                    "el => Boolean(document.getElementById('agentgym-popup-overlay')) && !Boolean(el.closest('#agentgym-popup-overlay'))"
                )
                if blocked:
                    return (
                        f"click error: element id={el_id} is blocked by active popup overlay.\n\n{await self._render_dom_and_screenshot()}",
                        False,
                    )
                await locator.click(timeout=500)
                await page.wait_for_load_state("domcontentloaded")
                return await self._render_dom_and_screenshot(), False

            if call.tool == "type":
                el_id = int(call.args["id"])
                text = str(call.args["text"])
                locator = page.locator(f'[data-agentgym-id="{el_id}"]').first
                if await locator.count() == 0:
                    return (
                        f"type error: no element with id={el_id}.\n\n{await self._render_dom_and_screenshot()}",
                        False,
                    )
                meta = await locator.evaluate(
                    "el => ({tag: el.tagName, type: (el.getAttribute('type') || '').toLowerCase(), blocked: Boolean(document.getElementById('agentgym-popup-overlay')) && !Boolean(el.closest('#agentgym-popup-overlay'))})"
                )
                if meta["blocked"]:
                    return (
                        f"type error: element id={el_id} is blocked by active popup overlay.\n\n{await self._render_dom_and_screenshot()}",
                        False,
                    )
                if meta["tag"] not in ("INPUT", "TEXTAREA") or meta["type"] in (
                    "submit",
                    "button",
                    "checkbox",
                    "radio",
                    "hidden",
                ):
                    return (
                        f"type error: element id={el_id} ({meta['tag']}) is not a text input.\n\n{await self._render_dom_and_screenshot()}",
                        False,
                    )
                await locator.fill(text, timeout=500)
                return await self._render_dom_and_screenshot(), False

            if call.tool == "select":
                el_id = int(call.args["id"])
                option = str(call.args["option"])
                locator = page.locator(f'[data-agentgym-id="{el_id}"]').first
                if await locator.count() == 0:
                    return (
                        f"select error: no element with id={el_id}.\n\n{await self._render_dom_and_screenshot()}",
                        False,
                    )
                meta = await locator.evaluate(
                    "(el, opt) => ({tag: el.tagName, blocked: Boolean(document.getElementById('agentgym-popup-overlay')) && !Boolean(el.closest('#agentgym-popup-overlay')), match: el.tagName === 'SELECT' && Array.from(el.options).some(o => o.value === opt || o.text === opt)})",
                    option,
                )
                if meta["blocked"]:
                    return (
                        f"select error: element id={el_id} is blocked by active popup overlay.\n\n{await self._render_dom_and_screenshot()}",
                        False,
                    )
                if meta["tag"] != "SELECT":
                    return (
                        f"select error: element id={el_id} ({meta['tag']}) is not a <select> element.\n\n{await self._render_dom_and_screenshot()}",
                        False,
                    )
                if not meta["match"]:
                    return (
                        f"select error: option {option!r} not found on element id={el_id}.\n\n{await self._render_dom_and_screenshot()}",
                        False,
                    )
                try:
                    await locator.select_option(value=option, timeout=500)
                except PlaywrightError:
                    await locator.select_option(label=option, timeout=500)
                return await self._render_dom_and_screenshot(), False

            if call.tool == "scroll":
                direction = str(call.args["direction"]).lower()
                if direction not in ("up", "down"):
                    return "scroll error: direction must be 'up' or 'down'.", False
                delta = 450 if direction == "down" else -450
                await page.evaluate(f"window.scrollBy(0, {delta})")
                return await self._render_dom_and_screenshot(), False

            if call.tool == "goto":
                raw_url = str(call.args["url"]).strip()
                target = urljoin(f"{self.base_url}/", raw_url)
                parsed = urlparse(target)
                if parsed.scheme != "http" or parsed.netloc != f"127.0.0.1:{self._port}":
                    return (
                        f"goto error: external navigation blocked ({raw_url!r}). "
                        f"Only {self.base_url} is allowed.\n\n{await self._render_dom_and_screenshot()}",
                        False,
                    )
                await page.goto(target, wait_until="domcontentloaded")
                return await self._render_dom_and_screenshot(), False

        except (PlaywrightError, ValueError, KeyError) as exc:
            return f"{call.tool} error: {exc}\n\n{await self._render_dom_and_screenshot()}", False

        raise ValueError(f"Unsupported tool: {call.tool!r}")

    def _extra_info(self) -> dict[str, Any]:
        if self.include_screenshot and self._last_screenshot_b64 is not None:
            return {"screenshot_b64": self._last_screenshot_b64}
        return {}

    async def _export_verification_state(self, task: Task) -> Any:
        state = self._store.require_state()
        return {"submitted_record": state.submitted_record}

    async def _teardown_episode(self) -> None:
        if self._page is not None:
            with contextlib.suppress(Exception):
                await self._page.close()
            self._page = None
        if self._context is not None:
            with contextlib.suppress(Exception):
                await self._context.close()
            self._context = None
        self._store.clear()
        self._last_screenshot_b64 = None

    async def aclose(self) -> None:
        await super().aclose()
        if self._browser is not None:
            with contextlib.suppress(Exception):
                await self._browser.close()
            self._browser = None
        if self._playwright is not None:
            with contextlib.suppress(Exception):
                await self._playwright.stop()
            self._playwright = None
        if self._uvicorn_server is not None and self._server_task is not None:
            self._uvicorn_server.should_exit = True
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._server_task, timeout=3.0)
            self._uvicorn_server = None
            self._server_task = None
            self._port = None
