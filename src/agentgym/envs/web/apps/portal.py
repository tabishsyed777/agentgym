"""CivicPortal multi-step form-filling mock FastAPI routes and procedural scenario builder."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, Form
from fastapi.responses import HTMLResponse, RedirectResponse

from agentgym.envs.web.apps.common import (
    EpisodeWebState,
    WebStateStore,
    esc,
    make_dom_token,
    render_page,
)

_DEPARTMENTS = ["Engineering", "Research", "Operations", "Security"]
_REQUEST_TYPES = ["Equipment Grant", "Travel Permit", "Cloud Quota", "Vendor Onboarding"]
_PRIORITIES = ["low", "normal", "urgent"]
_APPLICANTS = [
    ("Dr. Priya Nair", "priya.nair@example.org"),
    ("Jordan Lee", "jordan.lee@example.org"),
    ("Samira Haddad", "samira.h@example.org"),
    ("Evan Mercer", "e.mercer@example.org"),
]
_TITLES = [
    "Cluster GPU Expansion",
    "Zero-Trust Audit Tooling",
    "Robotics Lab Sensors",
    "Distributed Eval Pipeline",
]


@dataclass(frozen=True, slots=True)
class PortalScenario:
    prompt: str
    inventory: dict[str, Any]
    ground_truth: dict[str, Any]


def build_portal_scenario(rng: random.Random, difficulty: int) -> PortalScenario:
    name, email = rng.choice(_APPLICANTS)
    dept = rng.choice(_DEPARTMENTS)
    req_type = rng.choice(_REQUEST_TYPES)
    title = f"{rng.choice(_TITLES)} #{rng.randint(10, 99)}"
    budget = rng.randint(1200, 15000)
    priority = rng.choice(_PRIORITIES)

    prompt = (
        "On CivicPortal (`http://127.0.0.1:<port>/portal/`), complete the 2-step request form with:\n"
        f"- Applicant Name: `{name}`\n"
        f"- Email: `{email}`\n"
        f"- Department: `{dept}`\n"
        f"- Request Type: `{req_type}`\n"
        f"- Project Title: `{title}`\n"
        f"- Budget (USD): `{budget}`\n"
        f"- Priority: `{priority}`\n"
        "- Confirm terms agreement (`Yes` / checked)\n"
        "Submit the application on Step 2, then call `submit`."
    )

    return PortalScenario(
        prompt=prompt,
        inventory={
            "departments": list(_DEPARTMENTS),
            "request_types": list(_REQUEST_TYPES),
            "priorities": list(_PRIORITIES),
        },
        ground_truth={
            "site_type": "portal",
            "applicant_name": name,
            "email": email,
            "department": dept,
            "request_type": req_type,
            "project_title": title,
            "budget_usd": budget,
            "priority": priority,
            "agreed_terms": True,
        },
    )


def create_portal_router(store: WebStateStore) -> APIRouter:
    """Create FastAPI router for the CivicPortal multi-step form app."""
    router = APIRouter(prefix="/portal")

    def _nav(state: EpisodeWebState) -> list[tuple[str, str]]:
        return [
            ("/portal/", "Step 1: Applicant"),
            ("/portal/step2", "Step 2: Project"),
            ("/portal/confirmation", "Submission Status"),
        ]

    @router.get("/", response_class=HTMLResponse)
    async def portal_step1() -> str:
        state = store.require_state()
        rand = state.perturbations.randomize_dom_ids
        depts: list[str] = state.inventory.get("departments", _DEPARTMENTS)
        reqs: list[str] = state.inventory.get("request_types", _REQUEST_TYPES)

        dept_opts = "".join(f'<option value="{esc(d)}">{esc(d)}</option>' for d in depts)
        req_opts = "".join(f'<option value="{esc(r)}">{esc(r)}</option>' for r in reqs)

        fields = [
            f'<div class="field"><label>Applicant Name</label>'
            f'<input type="text" name="applicant_name" id="{esc(make_dom_token(state.seed, "app-name", rand))}" required></div>',
            f'<div class="field"><label>Email</label>'
            f'<input type="email" name="email" id="{esc(make_dom_token(state.seed, "app-email", rand))}" required></div>',
            f'<div class="field"><label>Department</label>'
            f'<select name="department" id="{esc(make_dom_token(state.seed, "app-dept", rand))}">{dept_opts}</select></div>',
            f'<div class="field"><label>Request Type</label>'
            f'<select name="request_type" id="{esc(make_dom_token(state.seed, "app-req", rand))}">{req_opts}</select></div>',
        ]
        if state.perturbations.shuffle_layout:
            random.Random(f"{state.seed}:portal1").shuffle(fields)

        body = (
            "<h1>CivicPortal — Step 1 of 2</h1>"
            '<form method="post" action="/portal/step1">'
            + "".join(fields)
            + f'<button type="submit" id="{esc(make_dom_token(state.seed, "next-step", rand))}">Next Step</button>'
            "</form>"
        )
        return render_page(
            title="CivicPortal Step 1", body_html=body, state=state, nav_links=_nav(state)
        )

    @router.post("/step1")
    async def post_step1(
        applicant_name: str = Form(...),
        email: str = Form(...),
        department: str = Form(...),
        request_type: str = Form(...),
    ) -> RedirectResponse:
        state = store.require_state()
        state.draft["applicant_name"] = applicant_name.strip()
        state.draft["email"] = email.strip()
        state.draft["department"] = department.strip()
        state.draft["request_type"] = request_type.strip()
        return RedirectResponse(url="/portal/step2", status_code=303)

    @router.get("/step2", response_class=HTMLResponse)
    async def portal_step2() -> str:
        state = store.require_state()
        rand = state.perturbations.randomize_dom_ids
        priorities: list[str] = state.inventory.get("priorities", _PRIORITIES)
        prio_opts = "".join(f'<option value="{esc(p)}">{esc(p)}</option>' for p in priorities)

        fields = [
            f'<div class="field"><label>Project Title</label>'
            f'<input type="text" name="project_title" id="{esc(make_dom_token(state.seed, "proj-title", rand))}" required></div>',
            f'<div class="field"><label>Budget (USD)</label>'
            f'<input type="number" name="budget_usd" id="{esc(make_dom_token(state.seed, "proj-budget", rand))}" required></div>',
            f'<div class="field"><label>Priority</label>'
            f'<select name="priority" id="{esc(make_dom_token(state.seed, "proj-prio", rand))}">{prio_opts}</select></div>',
            f'<div class="field"><label>Agree to Terms</label>'
            f'<select name="agree_terms" id="{esc(make_dom_token(state.seed, "proj-terms", rand))}">'
            '<option value="no">No</option><option value="yes">Yes</option></select></div>',
        ]
        if state.perturbations.shuffle_layout:
            random.Random(f"{state.seed}:portal2").shuffle(fields)

        body = (
            "<h1>CivicPortal — Step 2 of 2</h1>"
            '<form method="post" action="/portal/submit">'
            + "".join(fields)
            + f'<button type="submit" id="{esc(make_dom_token(state.seed, "submit-app", rand))}">Submit Application</button>'
            "</form>"
        )
        return render_page(
            title="CivicPortal Step 2", body_html=body, state=state, nav_links=_nav(state)
        )

    @router.post("/submit")
    async def portal_submit(
        project_title: str = Form(...),
        budget_usd: int = Form(...),
        priority: str = Form("normal"),
        agree_terms: str = Form("no"),
    ) -> RedirectResponse:
        state = store.require_state()
        agreed = agree_terms.strip().lower() in ("yes", "true", "1", "on")
        state.submitted_record = {
            "site_type": "portal",
            "applicant_name": state.draft.get("applicant_name", ""),
            "email": state.draft.get("email", ""),
            "department": state.draft.get("department", ""),
            "request_type": state.draft.get("request_type", ""),
            "project_title": project_title.strip(),
            "budget_usd": int(budget_usd),
            "priority": priority.strip(),
            "agreed_terms": agreed,
        }
        return RedirectResponse(url="/portal/confirmation", status_code=303)

    @router.get("/confirmation", response_class=HTMLResponse)
    async def portal_confirmation() -> str:
        state = store.require_state()
        rec = state.submitted_record
        if not rec or rec.get("site_type") != "portal":
            body = "<h1>No Application Submitted Yet</h1>"
        else:
            body = (
                "<h1>Application Submitted</h1>"
                '<div class="alert">'
                f"Applicant: {esc(rec['applicant_name'])} ({esc(rec['department'])})<br>"
                f"Project: {esc(rec['project_title'])} | Budget: ${rec['budget_usd']} | "
                f"Priority: {esc(rec['priority'])} | Terms Agreed: {rec['agreed_terms']}"
                "</div>"
            )
        return render_page(
            title="Submission Confirmation", body_html=body, state=state, nav_links=_nav(state)
        )

    return router
