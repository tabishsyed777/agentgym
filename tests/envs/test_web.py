"""End-to-end Playwright + FastAPI tests for WebEnv."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

from gymnasium.utils.env_checker import check_env

from agentgym.core.trajectory import TrajectoryLogger
from agentgym.core.types import RewardConfig
from agentgym.envs.web import PerturbationConfig, WebEnv, WebGenerator


def _action(tool: str, **args: object) -> str:
    return json.dumps({"tool": tool, "args": args})


def _find_id(obs: str, pattern: str) -> int:
    m = re.search(rf"\[id=(\d+)\]\s+{pattern}", obs)
    assert m is not None, f"Pattern {pattern!r} not found in observation:\n{obs}"
    return int(m.group(1))


def test_web_generator_determinism_and_randomization() -> None:
    for site in ("travel", "store", "portal"):
        gen = WebGenerator(site_type=site)
        t1 = gen.generate(seed=10, difficulty=3)
        t2 = gen.generate(seed=10, difficulty=3)
        t3 = gen.generate(seed=11, difficulty=3)
        t4 = gen.generate(seed=12, difficulty=3)
        assert t1.task_id == t2.task_id
        assert t1.ground_truth == t2.ground_truth
        assert t1.ground_truth != t3.ground_truth
        assert len({t1.prompt, t3.prompt, t4.prompt}) >= 2
        assert t1.public_metadata["perturbations"]["enable_popups"] is True
        assert t1.public_metadata["perturbations"]["shuffle_layout"] is True


async def test_web_travel_booking_e2e_with_popup_and_shuffle() -> None:
    # Difficulty 3 activates popups, layout shuffle, DOM ID randomization, and total-cost comparison
    env = WebEnv(
        difficulty=3,
        site_type="travel",
        reward_config=RewardConfig(mode="partial", step_penalty=-0.01, success_reward=1.0),
    )
    try:
        obs, _ = await env.areset(seed=14)
        assert env._task is not None
        gt = env._task.ground_truth

        # Dismiss active popup overlay
        assert "[POPUP OVERLAY ACTIVE" in obs
        close_id = _find_id(obs, r'button "Close Popup"')
        obs, _, _, _, _ = await env.astep(_action("click", id=close_id))
        assert "[POPUP OVERLAY ACTIVE" not in obs

        # Fill search form
        obs, _, _, _, _ = await env.astep(
            _action("select", id=_find_id(obs, r'select\[name="origin"\]'), option=gt["origin"])
        )
        obs, _, _, _, _ = await env.astep(
            _action("select", id=_find_id(obs, r'select\[name="dest"\]'), option=gt["destination"])
        )
        obs, _, _, _, _ = await env.astep(
            _action("select", id=_find_id(obs, r'select\[name="date"\]'), option=gt["date"])
        )
        obs, _, _, _, _ = await env.astep(
            _action("click", id=_find_id(obs, r'button "Search Flights"'))
        )

        # Select cheapest valid flight
        target_fid = gt["valid_flight_ids"][0]
        obs, _, _, _, _ = await env.astep(
            _action("click", id=_find_id(obs, rf'link "Select Flight {re.escape(target_fid)}"'))
        )

        # Fill passenger & bag options
        obs, _, _, _, _ = await env.astep(
            _action(
                "type",
                id=_find_id(obs, r'input\[type="text", name="passenger_name"\]'),
                text=gt["passenger_name"],
            )
        )
        bag_opt = "yes" if gt["checked_bag"] else "no"
        obs, _, _, _, _ = await env.astep(
            _action("select", id=_find_id(obs, r'select\[name="checked_bag"\]'), option=bag_opt)
        )
        obs, _, _, _, _ = await env.astep(
            _action(
                "select", id=_find_id(obs, r'select\[name="seat_class"\]'), option=gt["seat_class"]
            )
        )
        obs, _, _, _, _ = await env.astep(
            _action("click", id=_find_id(obs, r'button "Complete Booking"'))
        )
        assert "Booking Confirmed" in obs

        # Submit for backend DB verification
        obs_sub, rew, term, trunc, info = await env.astep(_action("submit"))
        assert term is True and trunc is False
        assert info["verification"]["passed"] is True
        assert rew > 0.8
        assert "passed=True" in obs_sub
    finally:
        await env.aclose()


async def test_web_store_checkout_e2e() -> None:
    env = WebEnv(
        difficulty=3,
        site_type="store",
        perturbations=PerturbationConfig(
            shuffle_layout=True, enable_popups=False, randomize_dom_ids=True
        ),
        reward_config=RewardConfig(mode="partial", step_penalty=-0.01, success_reward=1.0),
    )
    try:
        obs, _ = await env.areset(seed=25)
        assert env._task is not None
        gt = env._task.ground_truth

        # Filter catalog by target product name so we interact cleanly with its card
        obs, _, _, _, _ = await env.astep(
            _action(
                "type", id=_find_id(obs, r'input\[type="text", name="q"\]'), text=gt["product_name"]
            )
        )
        obs, _, _, _, _ = await env.astep(_action("click", id=_find_id(obs, r'button "Filter"')))

        obs, _, _, _, _ = await env.astep(
            _action("select", id=_find_id(obs, r'select\[name="variant"\]'), option=gt["variant"])
        )
        obs, _, _, _, _ = await env.astep(
            _action(
                "type", id=_find_id(obs, r'input\[type="number", name="qty"\]'), text=str(gt["qty"])
            )
        )
        obs, _, _, _, _ = await env.astep(
            _action("click", id=_find_id(obs, rf'button "Add {re.escape(gt["product_name"])}"'))
        )

        # Checkout page
        obs, _, _, _, _ = await env.astep(
            _action(
                "type",
                id=_find_id(obs, r'input\[type="text", name="shipping_name"\]'),
                text=gt["shipping_name"],
            )
        )
        obs, _, _, _, _ = await env.astep(
            _action(
                "type",
                id=_find_id(obs, r'input\[type="text", name="shipping_address"\]'),
                text=gt["shipping_address"],
            )
        )
        if gt["promo_code"]:
            obs, _, _, _, _ = await env.astep(
                _action(
                    "type",
                    id=_find_id(obs, r'input\[type="text", name="promo_code"\]'),
                    text=gt["promo_code"],
                )
            )
        obs, _, _, _, _ = await env.astep(
            _action("click", id=_find_id(obs, r'button "Place Order"'))
        )
        assert "Order Confirmed" in obs

        _, _, term, _, info = await env.astep(_action("submit"))
        assert term is True
        assert info["verification"]["passed"] is True
    finally:
        await env.aclose()


async def test_web_portal_two_step_form_e2e() -> None:
    env = WebEnv(
        difficulty=2,
        site_type="portal",
        perturbations=PerturbationConfig(shuffle_layout=False, enable_popups=False),
    )
    try:
        obs, _ = await env.areset(seed=33)
        assert env._task is not None
        gt = env._task.ground_truth

        await env.astep(
            _action(
                "type",
                id=_find_id(obs, r'input\[type="text", name="applicant_name"\]'),
                text=gt["applicant_name"],
            )
        )
        await env.astep(
            _action(
                "type", id=_find_id(obs, r'input\[type="email", name="email"\]'), text=gt["email"]
            )
        )
        await env.astep(
            _action(
                "select", id=_find_id(obs, r'select\[name="department"\]'), option=gt["department"]
            )
        )
        await env.astep(
            _action(
                "select",
                id=_find_id(obs, r'select\[name="request_type"\]'),
                option=gt["request_type"],
            )
        )
        obs, _, _, _, _ = await env.astep(_action("click", id=_find_id(obs, r'button "Next Step"')))

        await env.astep(
            _action(
                "type",
                id=_find_id(obs, r'input\[type="text", name="project_title"\]'),
                text=gt["project_title"],
            )
        )
        await env.astep(
            _action(
                "type",
                id=_find_id(obs, r'input\[type="number", name="budget_usd"\]'),
                text=str(gt["budget_usd"]),
            )
        )
        await env.astep(
            _action("select", id=_find_id(obs, r'select\[name="priority"\]'), option=gt["priority"])
        )
        await env.astep(
            _action("select", id=_find_id(obs, r'select\[name="agree_terms"\]'), option="yes")
        )
        obs, _, _, _, _ = await env.astep(
            _action("click", id=_find_id(obs, r'button "Submit Application"'))
        )
        assert "Application Submitted" in obs

        _, _, term, _, info = await env.astep(_action("submit"))
        assert term is True
        assert info["verification"]["passed"] is True
    finally:
        await env.aclose()


async def test_web_goto_security_scroll_and_screenshot() -> None:
    env = WebEnv(
        difficulty=1,
        site_type="travel",
        include_screenshot=True,
    )
    try:
        _obs, info = await env.areset(seed=5)
        assert "screenshot_b64" in info
        png_bytes = base64.b64decode(info["screenshot_b64"])
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

        # External URLs must be blocked
        obs_ext, _, _, _, _ = await env.astep(_action("goto", url="https://example.com"))
        assert "external navigation blocked" in obs_ext

        obs_scr, _, _, _, _ = await env.astep(_action("scroll", direction="down"))
        assert "URL:" in obs_scr

        # Submitting without completing booking must fail verification
        _, rew, term, _, info_sub = await env.astep(_action("submit"))
        assert term is True
        assert info_sub["verification"]["passed"] is False
        assert rew < 0.0
    finally:
        await env.aclose()


def test_web_gymnasium_check_env_and_logging(tmp_path: Path) -> None:
    log_file = tmp_path / "web.jsonl"
    env = WebEnv(
        difficulty=1,
        site_type="travel",
        logger=TrajectoryLogger(log_file),
        render_mode="ansi",
    )
    try:
        check_env(env, skip_render_check=True)
        obs, info = env.reset(seed=7)
        assert env.observation_space.contains(obs)
        assert "ground_truth" not in info["task"]
        _, _, term, _, _ = env.step(_action("submit"))
        assert term is True
    finally:
        env.close()

    episodes = list(TrajectoryLogger.iter_episodes(log_file))
    assert len(episodes) == 1
    assert episodes[0].env_name == "web"
