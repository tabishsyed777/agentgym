"""ByteMart Store checkout mock FastAPI routes and procedural scenario builder."""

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

_CATEGORIES = ["Hardware", "Accessories", "Audio", "Office"]
_VARIANTS = ["Black", "Silver", "Blue"]
_PROMOS = {"SAVE10": 10, "VIP15": 15, "SPRING20": 20}
_CUSTOMERS = [
    ("Nina Brooks", "412 Maple Ave, Seattle WA"),
    ("Carlos Vega", "88 Pine St, Austin TX"),
    ("Hana Sato", "205 Oak Blvd, Boston MA"),
    ("Liam O'Connor", "77 Cedar Ln, Denver CO"),
]


@dataclass(frozen=True, slots=True)
class StoreScenario:
    prompt: str
    inventory: dict[str, Any]
    ground_truth: dict[str, Any]


def build_store_scenario(rng: random.Random, difficulty: int) -> StoreScenario:
    n_products = 3 + difficulty
    adjectives = ["Pro", "Lite", "Ultra", "Compact", "Studio", "Nano", "Core", "Edge"]
    nouns = ["Keyboard", "Mouse", "Headset", "Webcam", "Hub", "Microphone", "Lamp", "Stand"]

    used_names: set[str] = set()
    products: list[dict[str, Any]] = []
    for idx in range(n_products):
        while True:
            name = f"{rng.choice(adjectives)} {rng.choice(nouns)}"
            if name not in used_names:
                used_names.add(name)
                break
        products.append(
            {
                "product_id": f"SKU-{100 + idx}",
                "name": name,
                "category": _CATEGORIES[idx % len(_CATEGORIES)],
                "price": rng.randint(25, 190),
                "variants": list(_VARIANTS),
            }
        )

    target = rng.choice(products)
    qty = rng.randint(1, 3) if difficulty >= 2 else 1
    variant = rng.choice(_VARIANTS)
    promo = rng.choice(list(_PROMOS)) if difficulty >= 3 else ""
    shipping_name, shipping_addr = rng.choice(_CUSTOMERS)

    subtotal = int(target["price"]) * qty
    discount_pct = _PROMOS.get(promo, 0)
    expected_total = round(subtotal * (1.0 - discount_pct / 100.0), 2)

    rng.shuffle(products)
    promo_note = f" with promo code `{promo}`" if promo else " (no promo code)"
    prompt = (
        f"On ByteMart Store (`http://127.0.0.1:<port>/store/`), add {qty}x `{target['name']}` "
        f"in variant `{variant}` to your cart, proceed to checkout{promo_note}, "
        f"and place the order shipping to `{shipping_name}` at `{shipping_addr}`.\n"
        "Call `submit` once your order is confirmed."
    )

    return StoreScenario(
        prompt=prompt,
        inventory={
            "products": products,
            "promos": dict(_PROMOS),
        },
        ground_truth={
            "site_type": "store",
            "product_id": target["product_id"],
            "product_name": target["name"],
            "variant": variant,
            "qty": qty,
            "promo_code": promo,
            "shipping_name": shipping_name,
            "shipping_address": shipping_addr,
            "expected_total": expected_total,
        },
    )


def create_store_router(store: WebStateStore) -> APIRouter:
    """Create FastAPI router for the ByteMart store checkout mock site."""
    router = APIRouter(prefix="/store")

    def _nav(state: EpisodeWebState) -> list[tuple[str, str]]:
        cart_count = sum(int(it["qty"]) for it in state.cart)
        return [
            ("/store/", "Catalog"),
            ("/store/cart", f"Cart ({cart_count})"),
            ("/store/confirmation", "Order Status"),
        ]

    @router.get("/", response_class=HTMLResponse)
    async def store_catalog(q: str = Query("")) -> str:
        state = store.require_state()
        products: list[dict[str, Any]] = list(state.inventory.get("products", []))
        if q.strip():
            needle = q.strip().lower()
            products = [p for p in products if needle in p["name"].lower()]

        rand = state.perturbations.randomize_dom_ids
        if state.perturbations.shuffle_layout:
            random.Random(f"{state.seed}:catalog").shuffle(products)

        search_html = (
            '<form method="get" action="/store/">'
            f'<input type="text" name="q" value="{esc(q)}" placeholder="Search products..." '
            f'id="{esc(make_dom_token(state.seed, "search-q", rand))}">'
            f'<button type="submit" id="{esc(make_dom_token(state.seed, "search-go", rand))}">Filter</button>'
            "</form>"
        )

        cards = []
        for p in products:
            pid = p["product_id"]
            var_opts = "".join(f'<option value="{esc(v)}">{esc(v)}</option>' for v in p["variants"])
            cards.append(
                '<div class="card">'
                f"<strong>{esc(p['name'])}</strong> ({esc(p['category'])}) — ${p['price']}<br>"
                '<form method="post" action="/store/cart/add">'
                f'<input type="hidden" name="product_id" value="{esc(pid)}">'
                f'Variant: <select name="variant" id="{esc(make_dom_token(state.seed, f"var-{pid}", rand))}">{var_opts}</select> '
                f'Qty: <input type="number" name="qty" value="1" min="1" max="10" id="{esc(make_dom_token(state.seed, f"qty-{pid}", rand))}"> '
                f'<button type="submit" id="{esc(make_dom_token(state.seed, f"add-{pid}", rand))}">Add {esc(p["name"])}</button>'
                "</form></div>"
            )

        body = f"<h1>ByteMart Catalog</h1>{search_html}" + "".join(cards)
        return render_page(
            title="ByteMart Store", body_html=body, state=state, nav_links=_nav(state)
        )

    @router.post("/cart/add")
    async def add_to_cart(
        product_id: str = Form(...),
        variant: str = Form("Black"),
        qty: int = Form(1),
    ) -> RedirectResponse:
        state = store.require_state()
        products: list[dict[str, Any]] = state.inventory.get("products", [])
        prod = next((p for p in products if p["product_id"] == product_id), None)
        if prod is not None and qty > 0:
            state.cart.append(
                {
                    "product_id": prod["product_id"],
                    "product_name": prod["name"],
                    "variant": variant,
                    "qty": int(qty),
                    "unit_price": int(prod["price"]),
                }
            )
        return RedirectResponse(url="/store/cart", status_code=303)

    @router.get("/cart", response_class=HTMLResponse)
    async def view_cart() -> str:
        state = store.require_state()
        rand = state.perturbations.randomize_dom_ids
        if not state.cart:
            body = '<h1>Your Cart is Empty</h1><p><a href="/store/">Browse Catalog</a></p>'
            return render_page(title="Cart", body_html=body, state=state, nav_links=_nav(state))

        items_html = "".join(
            f"<li>{it['qty']}x {esc(it['product_name'])} ({esc(it['variant'])}) — ${it['unit_price']} each</li>"
            for it in state.cart
        )
        fields = [
            f'<div class="field"><label>Shipping Name</label>'
            f'<input type="text" name="shipping_name" id="{esc(make_dom_token(state.seed, "ship-name", rand))}" required></div>',
            f'<div class="field"><label>Shipping Address</label>'
            f'<input type="text" name="shipping_address" id="{esc(make_dom_token(state.seed, "ship-addr", rand))}" required></div>',
            f'<div class="field"><label>Promo Code (optional)</label>'
            f'<input type="text" name="promo_code" id="{esc(make_dom_token(state.seed, "promo", rand))}"></div>',
        ]
        if state.perturbations.shuffle_layout:
            random.Random(f"{state.seed}:cart").shuffle(fields)

        body = (
            "<h1>Shopping Cart &amp; Checkout</h1>"
            f"<ul>{items_html}</ul>"
            '<form method="post" action="/store/checkout">'
            + "".join(fields)
            + f'<button type="submit" id="{esc(make_dom_token(state.seed, "place-order", rand))}">Place Order</button>'
            "</form>"
        )
        return render_page(title="Checkout", body_html=body, state=state, nav_links=_nav(state))

    @router.post("/checkout")
    async def store_checkout(
        shipping_name: str = Form(...),
        shipping_address: str = Form(...),
        promo_code: str = Form(""),
    ) -> RedirectResponse:
        state = store.require_state()
        if not state.cart:
            return RedirectResponse(url="/store/cart", status_code=303)

        promos: dict[str, int] = state.inventory.get("promos", {})
        clean_promo = promo_code.strip().upper()
        discount_pct = promos.get(clean_promo, 0)
        subtotal = sum(int(it["qty"]) * int(it["unit_price"]) for it in state.cart)
        total = round(subtotal * (1.0 - discount_pct / 100.0), 2)

        state.submitted_record = {
            "site_type": "store",
            "items": list(state.cart),
            "promo_code": clean_promo if clean_promo in promos else "",
            "shipping_name": shipping_name.strip(),
            "shipping_address": shipping_address.strip(),
            "total": total,
        }
        return RedirectResponse(url="/store/confirmation", status_code=303)

    @router.get("/confirmation", response_class=HTMLResponse)
    async def store_confirmation() -> str:
        state = store.require_state()
        rec = state.submitted_record
        if not rec or rec.get("site_type") != "store":
            body = "<h1>No Order Placed Yet</h1>"
        else:
            body = (
                "<h1>Order Confirmed</h1>"
                '<div class="alert">'
                f"Recipient: {esc(rec['shipping_name'])}, {esc(rec['shipping_address'])}<br>"
                f"Promo: {esc(rec['promo_code'] or 'none')} | Total Charged: ${rec['total']:.2f}"
                "</div>"
            )
        return render_page(
            title="Order Confirmation", body_html=body, state=state, nav_links=_nav(state)
        )

    return router
