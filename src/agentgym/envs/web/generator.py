"""Procedural task generator for WebEnv across travel, store, and portal domains."""

from __future__ import annotations

from typing import Literal

from agentgym.core.generator import validate_difficulty
from agentgym.core.seeding import make_rng
from agentgym.core.types import Task, ToolSpec
from agentgym.envs.web.apps.common import PerturbationConfig
from agentgym.envs.web.apps.portal import build_portal_scenario
from agentgym.envs.web.apps.store import build_store_scenario
from agentgym.envs.web.apps.travel import build_travel_scenario

WebSiteType = Literal["travel", "store", "portal", "mixed"]

WEB_TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="click",
        description="Click an interactive element by its numeric `[id=N]` from the observation.",
        parameters_schema={
            "type": "object",
            "properties": {"id": {"type": "integer", "description": "Element id N."}},
            "required": ["id"],
        },
    ),
    ToolSpec(
        name="type",
        description="Fill text into an input or textarea element `[id=N]`.",
        parameters_schema={
            "type": "object",
            "properties": {
                "id": {"type": "integer", "description": "Input element id N."},
                "text": {"type": "string", "description": "Text to type."},
            },
            "required": ["id", "text"],
        },
    ),
    ToolSpec(
        name="select",
        description="Select an option (by value or label) on a `<select>` element `[id=N]`.",
        parameters_schema={
            "type": "object",
            "properties": {
                "id": {"type": "integer", "description": "Select element id N."},
                "option": {"type": "string", "description": "Option value or visible text."},
            },
            "required": ["id", "option"],
        },
    ),
    ToolSpec(
        name="scroll",
        description="Scroll the page up or down.",
        parameters_schema={
            "type": "object",
            "properties": {
                "direction": {
                    "type": "string",
                    "enum": ["up", "down"],
                    "description": "Scroll direction.",
                }
            },
            "required": ["direction"],
        },
    ),
    ToolSpec(
        name="goto",
        description="Navigate to a path or URL on the local mock site (e.g. `/travel/`).",
        parameters_schema={
            "type": "object",
            "properties": {"url": {"type": "string", "description": "Target path or local URL."}},
            "required": ["url"],
        },
    ),
    ToolSpec(
        name="submit",
        description="Finish the episode and trigger authoritative backend verification.",
        parameters_schema={"type": "object", "properties": {}, "required": []},
    ),
)

_MAX_STEPS_BY_DIFFICULTY = {1: 12, 2: 14, 3: 16, 4: 18, 5: 20}


def default_perturbations_for_difficulty(difficulty: int) -> PerturbationConfig:
    """Return progressive robustness perturbations scaled by difficulty 1..5."""
    return PerturbationConfig(
        shuffle_layout=difficulty >= 3,
        enable_popups=difficulty >= 2,
        randomize_dom_ids=difficulty >= 3,
    )


class WebGenerator:
    """Deterministic procedural generator for WebEnv browser interaction tasks."""

    env_name = "web"

    def __init__(
        self,
        *,
        site_type: WebSiteType = "mixed",
        perturbations: PerturbationConfig | None = None,
    ) -> None:
        if site_type not in ("travel", "store", "portal", "mixed"):
            raise ValueError(f"Unsupported site_type: {site_type!r}")
        self.site_type: WebSiteType = site_type
        self.perturbations = perturbations

    def generate(self, seed: int, difficulty: int) -> Task:
        validate_difficulty(difficulty)
        rng = make_rng(seed, self.env_name, difficulty, self.site_type)
        chosen_site: Literal["travel", "store", "portal"] = (
            rng.choice(["travel", "store", "portal"])
            if self.site_type == "mixed"
            else self.site_type
        )
        pert = (
            self.perturbations
            if self.perturbations is not None
            else default_perturbations_for_difficulty(difficulty)
        )

        if chosen_site == "travel":
            scenario_t = build_travel_scenario(rng, difficulty)
            prompt, inventory, gt = scenario_t.prompt, scenario_t.inventory, scenario_t.ground_truth
        elif chosen_site == "store":
            scenario_s = build_store_scenario(rng, difficulty)
            prompt, inventory, gt = scenario_s.prompt, scenario_s.inventory, scenario_s.ground_truth
        else:
            scenario_p = build_portal_scenario(rng, difficulty)
            prompt, inventory, gt = scenario_p.prompt, scenario_p.inventory, scenario_p.ground_truth

        return Task(
            task_id=f"{chosen_site}-{seed}-d{difficulty}",
            env_name=self.env_name,
            seed=seed,
            difficulty=difficulty,
            prompt=prompt,
            tools=WEB_TOOLS,
            max_steps=_MAX_STEPS_BY_DIFFICULTY[difficulty],
            public_metadata={
                "site_type": chosen_site,
                "start_path": f"/{chosen_site}/",
                "perturbations": {
                    "shuffle_layout": pert.shuffle_layout,
                    "enable_popups": pert.enable_popups,
                    "randomize_dom_ids": pert.randomize_dom_ids,
                },
            },
            ground_truth={
                **gt,
                "inventory": inventory,
                "perturbations": {
                    "shuffle_layout": pert.shuffle_layout,
                    "enable_popups": pert.enable_popups,
                    "randomize_dom_ids": pert.randomize_dom_ids,
                },
            },
        )
