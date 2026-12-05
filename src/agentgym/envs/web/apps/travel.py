"""SkyHop Travel booking mock FastAPI routes and procedural scenario builder."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, Form, Query
from fastapi.responses import HTMLResponse, RedirectResponse

from agentgym.envs.web.apps.common import (
    EpisodeWebState,
    WebStateStore,
    esc,
    make_dom_token,
    render_page,
)

_CITIES = ["NYC", "SFO", "CHI", "BOS", "SEA", "AUS", "DEN"]
_AIRLINES = ["SkyHop", "AeroSwift", "CloudJet", "NorthStar"]
_PASSENGERS = ["Alice Chen", "Marcus Patel", "Elena Gomez", "David Kim", "Sara Ahmed"]
_DATES = ["2026-06-15", "2026-06-18", "2026-07-02", "2026-07-10"]


@dataclass(frozen=True, slots=True)
class TravelScenario:
    prompt: str
    inventory: dict[str, Any]
    ground_truth: dict[str, Any]


def build_travel_scenario(rng: random.Random, difficulty: int) -> TravelScenario:
    origin, dest = rng.sample(_CITIES, 2)
    target_date = rng.choice(_DATES)
    alt_date = rng.choice([d for d in _DATES if d != target_date])
    passenger = rng.choice(_PASSENGERS)
    need_bag = rng.choice([True, False]) if difficulty >= 2 else True
    seat_class = rng.choice(["economy", "premium"]) if difficulty >= 4 else "economy"

    n_matching = 2 + difficulty
    flights: list[dict[str, Any]] = []

    # Generate matching flights with randomized base fares and bag fees
    base_prices = rng.sample(range(120, 420, 15), n_matching)
    for idx in range(n_matching):
        fid = f"FL{rng.randint(100, 999)}-{idx}"
        airline = rng.choice(_AIRLINES)
        price = base_prices[idx]
        bag_fee = rng.choice([25, 35, 50, 65])
        dep_hour = 6 + idx * 3
        stops = 0 if (idx % 2 == 0 or difficulty < 3) else 1
        flights.append(
            {
                "flight_id": fid,
                "airline": airline,
                "origin": origin,
                "destination": dest,
                "date": target_date,
                "departure": f"{dep_hour:02d}:00",
                "stops": stops,
                "base_price": price,
                "bag_fee": bag_fee,
            }
        )

    # Distractor flights on wrong date or wrong route at tempting low prices (D3+)
    if difficulty >= 3:
        flights.append(
            {
                "flight_id": f"FL{rng.randint(100, 999)}-DIST1",
                "airline": rng.choice(_AIRLINES),
                "origin": origin,
                "destination": dest,
                "date": alt_date,
                "departure": "07:30",
                "stops": 0,
                "base_price": 75,
                "bag_fee": 20,
            }
        )
        other_dest = rng.choice([c for c in _CITIES if c not in (origin, dest)])
        flights.append(
            {
                "flight_id": f"FL{rng.randint(100, 999)}-DIST2",
                "airline": rng.choice(_AIRLINES),
                "origin": origin,
                "destination": other_dest,
                "date": target_date,
                "departure": "09:15",
                "stops": 0,
                "base_price": 80,
                "bag_fee": 20,
            }
        )

    # Shuffle display order
    rng.shuffle(flights)

    def _effective_cost(fl: dict[str, Any]) -> int:
        return int(fl["base_price"]) + (int(fl["bag_fee"]) if need_bag else 0)

    eligible = [
        fl
        for fl in flights
        if fl["origin"] == origin and fl["destination"] == dest and fl["date"] == target_date
    ]
    min_cost = min(_effective_cost(fl) for fl in eligible)
    valid_cheapest_ids = sorted(
        fl["flight_id"] for fl in eligible if _effective_cost(fl) == min_cost
    )

    bag_phrase = "with a checked bag" if need_bag else "with NO checked bag"
    class_phrase = f" in `{seat_class}` seat class" if difficulty >= 4 else ""
    cost_note = (
        " (comparing total price = base fare + checked bag fee)"
        if (need_bag and difficulty >= 3)
        else ""
    )
    prompt = (
        f"On SkyHop Travel (`http://127.0.0.1:<port>/travel/`), book the cheapest flight "
        f"from `{origin}` to `{dest}` on `{target_date}` for passenger `{passenger}` "
        f"{bag_phrase}{class_phrase}{cost_note}.\n"
        "Complete the booking form on the site, then call `submit` once confirmed."
    )

    return TravelScenario(
        prompt=prompt,
        inventory={
            "flights": flights,
            "cities": sorted(
                {
                    origin,
                    dest,
                    *[f["origin"] for f in flights],
                    *[f["destination"] for f in flights],
                }
            ),
            "dates": sorted({target_date, alt_date}),
        },
        ground_truth={
            "site_type": "travel",
            "origin": origin,
            "destination": dest,
            "date": target_date,
            "passenger_name": passenger,
            "checked_bag": need_bag,
            "seat_class": seat_class,
            "valid_flight_ids": valid_cheapest_ids,
            "expected_total_price": min_cost + (50 if seat_class == "premium" else 0),
        },
    )


def create_travel_router(store: WebStateStore) -> APIRouter:
    """Create FastAPI router for the SkyHop travel booking mock site."""
    router = APIRouter(prefix="/travel")

    def _nav(state: EpisodeWebState) -> list[tuple[str, str]]:
        return [("/travel/", "Search Flights"), ("/travel/confirmation", "Booking Status")]

    @router.get("/", response_class=HTMLResponse)
    async def travel_home() -> str:
        state = store.require_state()
        cities: list[str] = state.inventory.get("cities", _CITIES)
        dates: list[str] = state.inventory.get("dates", _DATES)
        rand = state.perturbations.randomize_dom_ids

        origin_opts = "".join(f'<option value="{esc(c)}">{esc(c)}</option>' for c in cities)
        dest_opts = "".join(f'<option value="{esc(c)}">{esc(c)}</option>' for c in cities)
        date_opts = "".join(f'<option value="{esc(d)}">{esc(d)}</option>' for d in dates)

        fields = [
            f'<div class="field"><label for="origin">Origin</label>'
            f'<select name="origin" id="{esc(make_dom_token(state.seed, "origin", rand))}">{origin_opts}</select></div>',
            f'<div class="field"><label for="dest">Destination</label>'
            f'<select name="dest" id="{esc(make_dom_token(state.seed, "dest", rand))}">{dest_opts}</select></div>',
            f'<div class="field"><label for="date">Departure Date</label>'
            f'<select name="date" id="{esc(make_dom_token(state.seed, "date", rand))}">{date_opts}</select></div>',
        ]
        if state.perturbations.shuffle_layout:
            rng = random.Random(state.seed)
            rng.shuffle(fields)

        body = (
            "<h1>SkyHop Flight Search</h1>"
            '<form method="get" action="/travel/results">'
            + "".join(fields)
            + f'<button type="submit" id="{esc(make_dom_token(state.seed, "search-btn", rand))}">Search Flights</button>'
            "</form>"
        )
        return render_page(
            title="SkyHop Travel", body_html=body, state=state, nav_links=_nav(state)
        )

    @router.get("/results", response_class=HTMLResponse)
    async def travel_results(
        origin: str = Query(""),
        dest: str = Query(""),
        date: str = Query(""),
    ) -> str:
        state = store.require_state()
        flights: list[dict[str, Any]] = state.inventory.get("flights", [])
        matches = [
            f
            for f in flights
            if f["origin"] == origin and f["destination"] == dest and f["date"] == date
        ]
        if not matches:
            body = (
                f"<h1>No flights found for {esc(origin)} to {esc(dest)} on {esc(date)}</h1>"
                '<p><a href="/travel/">Back to Search</a></p>'
            )
            return render_page(
                title="Flight Results", body_html=body, state=state, nav_links=_nav(state)
            )

        cards = []
        for f in matches:
            btn_id = make_dom_token(
                state.seed, f"select-{f['flight_id']}", state.perturbations.randomize_dom_ids
            )
            cards.append(
                '<div class="card">'
                f"<strong>{esc(f['airline'])} {esc(f['flight_id'])}</strong> | "
                f"{esc(f['origin'])} -&gt; {esc(f['destination'])} on {esc(f['date'])} at {esc(f['departure'])} | "
                f"Stops: {f['stops']} | Base Fare: ${f['base_price']} | Checked Bag Fee: ${f['bag_fee']}<br>"
                f'<a href="/travel/checkout/{esc(f["flight_id"])}" id="{esc(btn_id)}">'
                f"Select Flight {esc(f['flight_id'])}</a>"
                "</div>"
            )
        if state.perturbations.shuffle_layout:
            random.Random(f"{state.seed}:results").shuffle(cards)

        body = f"<h1>Flights: {esc(origin)} to {esc(dest)} on {esc(date)}</h1>" + "".join(cards)
        return render_page(
            title="Flight Results", body_html=body, state=state, nav_links=_nav(state)
        )

    @router.get("/checkout/{flight_id}", response_class=HTMLResponse)
    async def travel_checkout(flight_id: str) -> str:
        state = store.require_state()
        flights: list[dict[str, Any]] = state.inventory.get("flights", [])
        flight = next((f for f in flights if f["flight_id"] == flight_id), None)
        if flight is None:
            return render_page(
                title="Not Found",
                body_html="<h1>Flight not found</h1>",
                state=state,
                nav_links=_nav(state),
            )

        rand = state.perturbations.randomize_dom_ids
        fields = [
            f'<div class="field"><label>Passenger Full Name</label>'
            f'<input type="text" name="passenger_name" id="{esc(make_dom_token(state.seed, "passenger", rand))}" required></div>',
            f'<div class="field"><label>Checked Bag (+${flight["bag_fee"]})</label>'
            f'<select name="checked_bag" id="{esc(make_dom_token(state.seed, "bag", rand))}">'
            '<option value="no">No Checked Bag</option>'
            '<option value="yes">Add Checked Bag</option>'
            "</select></div>",
            f'<div class="field"><label>Seat Class</label>'
            f'<select name="seat_class" id="{esc(make_dom_token(state.seed, "seat", rand))}">'
            '<option value="economy">economy</option>'
            '<option value="premium">premium (+$50)</option>'
            "</select></div>",
        ]
        if state.perturbations.shuffle_layout:
            random.Random(f"{state.seed}:checkout").shuffle(fields)

        body = (
            f"<h1>Checkout: {esc(flight['airline'])} {esc(flight['flight_id'])}</h1>"
            f"<p>{esc(flight['origin'])} -&gt; {esc(flight['destination'])} on {esc(flight['date'])} | "
            f"Base Fare: ${flight['base_price']} | Bag Fee: ${flight['bag_fee']}</p>"
            '<form method="post" action="/travel/book">'
            f'<input type="hidden" name="flight_id" value="{esc(flight_id)}">'
            + "".join(fields)
            + f'<button type="submit" id="{esc(make_dom_token(state.seed, "book-btn", rand))}">Complete Booking</button>'
            "</form>"
        )
        return render_page(
            title="Flight Checkout", body_html=body, state=state, nav_links=_nav(state)
        )

    @router.post("/book")
    async def travel_book(
        flight_id: str = Form(...),
        passenger_name: str = Form(...),
        checked_bag: str = Form("no"),
        seat_class: str = Form("economy"),
    ) -> RedirectResponse:
        state = store.require_state()
        flights: list[dict[str, Any]] = state.inventory.get("flights", [])
        flight = next((f for f in flights if f["flight_id"] == flight_id), None)
        if flight is None:
            return RedirectResponse(url="/travel/", status_code=303)

        has_bag = checked_bag.strip().lower() in ("yes", "true", "1")
        total = (
            int(flight["base_price"])
            + (int(flight["bag_fee"]) if has_bag else 0)
            + (50 if seat_class == "premium" else 0)
        )
        state.submitted_record = {
            "site_type": "travel",
            "flight_id": flight["flight_id"],
            "origin": flight["origin"],
            "destination": flight["destination"],
            "date": flight["date"],
            "passenger_name": passenger_name.strip(),
            "checked_bag": has_bag,
            "seat_class": seat_class,
            "total_price": total,
        }
        return RedirectResponse(url="/travel/confirmation", status_code=303)

    @router.get("/confirmation", response_class=HTMLResponse)
    async def travel_confirmation() -> str:
        state = store.require_state()
        rec = state.submitted_record
        if not rec or rec.get("site_type") != "travel":
            body = "<h1>No Booking Completed Yet</h1>"
        else:
            body = (
                "<h1>Booking Confirmed</h1>"
                '<div class="alert">'
                f"Flight: {esc(rec['flight_id'])} | {esc(rec['origin'])} -&gt; {esc(rec['destination'])} on {esc(rec['date'])}<br>"
                f"Passenger: {esc(rec['passenger_name'])} | Checked Bag: {rec['checked_bag']} | "
                f"Seat Class: {esc(rec['seat_class'])} | Total Paid: ${rec['total_price']}"
                "</div>"
            )
        return render_page(
            title="Booking Confirmation", body_html=body, state=state, nav_links=_nav(state)
        )

    return router
