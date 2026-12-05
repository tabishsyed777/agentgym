"""Combined FastAPI application factory for WebEnv mock sites."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse

from agentgym.envs.web.apps.common import WebStateStore
from agentgym.envs.web.apps.portal import create_portal_router
from agentgym.envs.web.apps.store import create_store_router
from agentgym.envs.web.apps.travel import create_travel_router


def create_web_app(store: WebStateStore) -> FastAPI:
    """Build a self-contained FastAPI app serving travel, store, and portal routes."""
    app = FastAPI(title="AgentGym Mock Web Sites")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/_dismiss_popup")
    async def dismiss_popup(request: Request) -> RedirectResponse:
        state = store.require_state()
        state.popup_dismissed = True
        referer = request.headers.get("referer") or f"/{state.site_type}/"
        return RedirectResponse(url=referer, status_code=303)

    app.include_router(create_travel_router(store))
    app.include_router(create_store_router(store))
    app.include_router(create_portal_router(store))
    return app
