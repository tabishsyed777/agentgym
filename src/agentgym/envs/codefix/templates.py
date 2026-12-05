"""Procedural multi-file Python repository templates for CodeFixEnv."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

from agentgym.envs.codefix.bug_catalogue import BugInjection, apply_bug_injections


@dataclass(frozen=True, slots=True)
class GeneratedRepo:
    """Complete generated repository bundle before/after bug injection."""

    domain: str
    difficulty: int
    golden_files: dict[str, str]
    buggy_files: dict[str, str]
    visible_tests: dict[str, str]
    held_out_tests: dict[str, str]
    injections: tuple[BugInjection, ...]
    expected_total_tests: int


def _select_by_difficulty(
    rng: random.Random,
    difficulty: int,
    candidates: list[BugInjection],
    target_count: int,
) -> tuple[BugInjection, ...]:
    """Pick `target_count` non-overlapping bugs matching difficulty."""
    eligible = [b for b in candidates if b.min_difficulty <= difficulty]
    # Prefer bugs closer to the requested difficulty first, then shuffle within tier
    eligible.sort(key=lambda b: (-b.min_difficulty, rng.random()))
    chosen: list[BugInjection] = []
    used_files: set[str] = set()
    for bug in eligible:
        if bug.file_rel in used_files and len(eligible) - len(chosen) > target_count - len(chosen):
            continue
        chosen.append(bug)
        used_files.add(bug.file_rel)
        if len(chosen) == target_count:
            break
    if len(chosen) < target_count:
        for bug in eligible:
            if bug not in chosen:
                chosen.append(bug)
            if len(chosen) == target_count:
                break
    return tuple(chosen)


def _bug_count_for_difficulty(difficulty: int) -> int:
    return {1: 1, 2: 1, 3: 2, 4: 2, 5: 3}[difficulty]


def _build_inventory_repo(rng: random.Random, difficulty: int) -> GeneratedRepo:
    tax_pct = rng.choice([5, 8, 10, 12])
    bulk_min = rng.choice([3, 4, 5])
    bulk_pct = rng.choice([10, 15, 20])
    vip_pct = rng.choice([5, 10])
    free_ship = rng.choice([100, 120, 150])
    ship_fee = rng.choice([8, 10, 12])

    pricing_py = f'''"""Pricing primitives for the inventory package."""

TAX_RATE = {tax_pct} / 100.0
BULK_MIN_QTY = {bulk_min}
BULK_DISCOUNT = {bulk_pct} / 100.0


def line_subtotal(unit_price: float, qty: int) -> float:
    """Compute pre-discount line subtotal, applying bulk discount at BULK_MIN_QTY."""
    if qty <= 0:
        return 0.0
    total = unit_price * qty
    if qty >= BULK_MIN_QTY:
        total *= 1.0 - BULK_DISCOUNT
    return round(total, 2)


def apply_tax(amount: float) -> float:
    """Add sales tax to a non-negative amount."""
    if amount <= 0:
        return 0.0
    return round(amount * (1.0 + TAX_RATE), 2)
'''

    cart_py = '''"""Shopping cart state and item accumulation."""

from __future__ import annotations


def add_item(
    name: str,
    unit_price: float,
    qty: int,
    cart: list[dict[str, float | int | str]] | None = None,
) -> list[dict[str, float | int | str]]:
    """Append an item entry to `cart` (creating a fresh cart if omitted)."""
    if cart is None:
        cart = []
    if qty > 0:
        cart.append({"name": name, "unit_price": unit_price, "qty": qty})
    return cart


def cart_units(cart: list[dict[str, float | int | str]]) -> int:
    """Count total units across all cart entries."""
    return sum(int(item["qty"]) for item in cart)
'''

    discounts_py = f'''"""Coupon and tier discount helpers."""

from __future__ import annotations

VIP_RATE = {vip_pct} / 100.0
FREE_SHIP_MIN = {free_ship}.0
SHIP_FEE = {ship_fee}.0


def compute_net_discount(subtotal: float, is_vip: bool) -> float:
    """Return discounted subtotal after VIP discount."""
    if not is_vip or subtotal <= 0:
        return round(subtotal, 2)
    return round(subtotal * (1.0 - VIP_RATE), 2)


def compute_gross_surcharge(subtotal: float) -> float:
    """Add flat shipping fee unless subtotal meets FREE_SHIP_MIN."""
    if subtotal <= 0:
        return 0.0
    if subtotal >= FREE_SHIP_MIN:
        return round(subtotal, 2)
    return round(subtotal + SHIP_FEE, 2)
'''

    reporting_py = '''"""Order invoice generation with metadata preservation."""

from __future__ import annotations

import copy
from typing import Any

from inventory.discounts import compute_gross_surcharge, compute_net_discount
from inventory.pricing import apply_tax, line_subtotal


def build_invoice(
    items: list[dict[str, Any]],
    *,
    is_vip: bool = False,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute invoice totals without mutating caller-supplied metadata."""
    meta_copy = copy.deepcopy(metadata) if metadata is not None else {"tags": []}
    if "tags" not in meta_copy:
        meta_copy["tags"] = []

    raw_subtotal = round(
        sum(line_subtotal(float(it["unit_price"]), int(it["qty"])) for it in items),
        2,
    )
    after_vip = compute_net_discount(raw_subtotal, is_vip=is_vip)
    if is_vip and raw_subtotal > 0:
        meta_copy["tags"].append("vip")
    taxed = apply_tax(after_vip)
    final_total = compute_gross_surcharge(taxed)
    return {
        "subtotal": raw_subtotal,
        "after_vip": after_vip,
        "total": final_total,
        "metadata": meta_copy,
    }
'''

    audit_py = '''"""Summary audit metrics across multiple invoices."""

from __future__ import annotations

from typing import Any


def summarize_invoices(invoices: list[dict[str, Any]]) -> dict[str, float | int]:
    """Aggregate total revenue and invoice count."""
    if not invoices:
        return {"count": 0, "revenue": 0.0, "avg_total": 0.0}
    revenue = round(sum(float(inv["total"]) for inv in invoices), 2)
    return {
        "count": len(invoices),
        "revenue": revenue,
        "avg_total": round(revenue / len(invoices), 2),
    }
'''

    golden_all = {
        "inventory/pricing.py": pricing_py,
        "inventory/cart.py": cart_py,
    }
    if difficulty >= 2:
        golden_all["inventory/discounts.py"] = discounts_py
    if difficulty >= 3:
        golden_all["inventory/reporting.py"] = reporting_py
    if difficulty >= 5:
        golden_all["inventory/audit.py"] = audit_py

    candidates = [
        BugInjection(
            bug_id="inv_off_by_one",
            category="off_by_one",
            file_rel="inventory/pricing.py",
            fixed_snippet="    if qty >= BULK_MIN_QTY:",
            buggy_snippet="    if qty > BULK_MIN_QTY:",
            min_difficulty=1,
            description="Bulk discount misses exact threshold BULK_MIN_QTY.",
        ),
        BugInjection(
            bug_id="inv_wrong_op",
            category="wrong_operator",
            file_rel="inventory/pricing.py",
            fixed_snippet="    return round(amount * (1.0 + TAX_RATE), 2)",
            buggy_snippet="    return round(amount * (1.0 - TAX_RATE), 2)",
            min_difficulty=1,
            description="Tax subtracted instead of added.",
        ),
        BugInjection(
            bug_id="inv_mutable_default",
            category="mutable_default_arg",
            file_rel="inventory/cart.py",
            fixed_snippet='    cart: list[dict[str, float | int | str]] | None = None,\n) -> list[dict[str, float | int | str]]:\n    """Append an item entry to `cart` (creating a fresh cart if omitted)."""\n    if cart is None:\n        cart = []',
            buggy_snippet='    cart: list[dict[str, float | int | str]] = [],\n) -> list[dict[str, float | int | str]]:\n    """Append an item entry to `cart` (creating a fresh cart if omitted)."""',
            min_difficulty=2,
            description="Mutable default cart shared across calls.",
        ),
    ]
    if difficulty >= 2:
        candidates.append(
            BugInjection(
                bug_id="inv_missing_edge",
                category="missing_edge_case",
                file_rel="inventory/discounts.py",
                fixed_snippet="    if subtotal <= 0:\n        return 0.0\n    if subtotal >= FREE_SHIP_MIN:",
                buggy_snippet="    if subtotal >= FREE_SHIP_MIN:",
                min_difficulty=2,
                description="Zero-subtotal cart charged shipping fee.",
            )
        )
    if difficulty >= 3:
        candidates.append(
            BugInjection(
                bug_id="inv_wrong_import",
                category="wrong_import",
                file_rel="inventory/reporting.py",
                fixed_snippet="from inventory.discounts import compute_gross_surcharge, compute_net_discount",
                buggy_snippet="from inventory.discounts import compute_gross_surcharge, compute_gross_surcharge as compute_net_discount",
                min_difficulty=3,
                description="Wrong helper imported for VIP net discount.",
            )
        )
        candidates.append(
            BugInjection(
                bug_id="inv_shallow_copy",
                category="shallow_copy_mutation",
                file_rel="inventory/reporting.py",
                fixed_snippet='    meta_copy = copy.deepcopy(metadata) if metadata is not None else {"tags": []}',
                buggy_snippet='    meta_copy = dict(metadata) if metadata is not None else {"tags": []}',
                min_difficulty=4,
                description="Shallow copy mutates caller nested tags list.",
            )
        )
    if difficulty >= 5:
        candidates.append(
            BugInjection(
                bug_id="inv_int_div",
                category="integer_division",
                file_rel="inventory/audit.py",
                fixed_snippet='        "avg_total": round(revenue / len(invoices), 2),',
                buggy_snippet='        "avg_total": round(revenue // len(invoices), 2),',
                min_difficulty=5,
                description="Integer floor division truncates average invoice total.",
            )
        )

    injections = _select_by_difficulty(
        rng, difficulty, candidates, _bug_count_for_difficulty(difficulty)
    )
    buggy_files = apply_bug_injections(golden_all, injections)

    vis_lines = [
        "from inventory.pricing import apply_tax, line_subtotal, BULK_MIN_QTY, BULK_DISCOUNT, TAX_RATE",
        "from inventory.cart import add_item, cart_units",
        "",
        "def test_pricing_bulk_and_tax():",
        "    assert line_subtotal(10.0, BULK_MIN_QTY) == round(10.0 * BULK_MIN_QTY * (1.0 - BULK_DISCOUNT), 2)",
        "    assert apply_tax(100.0) == round(100.0 * (1.0 + TAX_RATE), 2)",
        "",
        "def test_cart_isolation():",
        "    c1 = add_item('pen', 2.0, 1)",
        "    c2 = add_item('book', 12.0, 2)",
        "    assert cart_units(c1) == 1",
        "    assert cart_units(c2) == 2",
    ]
    held_lines = [
        "from inventory.pricing import apply_tax, line_subtotal",
        "from inventory.cart import add_item",
        "",
        "def test_pricing_edge_cases():",
        "    assert line_subtotal(25.0, 0) == 0.0",
        "    assert apply_tax(0.0) == 0.0",
        "    c = add_item('empty', 5.0, 0)",
        "    assert c == []",
    ]
    if difficulty >= 2:
        vis_lines.extend(
            [
                "from inventory.discounts import compute_gross_surcharge",
                "def test_zero_shipping():",
                "    assert compute_gross_surcharge(0.0) == 0.0",
            ]
        )
        held_lines.extend(
            [
                "from inventory.discounts import compute_gross_surcharge, compute_net_discount, FREE_SHIP_MIN, VIP_RATE",
                "def test_discount_boundaries():",
                "    assert compute_net_discount(100.0, True) == round(100.0 * (1.0 - VIP_RATE), 2)",
                "    assert compute_gross_surcharge(FREE_SHIP_MIN) == FREE_SHIP_MIN",
            ]
        )
    if difficulty >= 3:
        vis_lines.extend(
            [
                "from inventory.reporting import build_invoice",
                "def test_invoice_vip_and_metadata():",
                "    meta = {'tags': ['online']}",
                "    inv = build_invoice([{'unit_price': 50.0, 'qty': 2}], is_vip=True, metadata=meta)",
                "    assert inv['after_vip'] < inv['subtotal']",
                "    assert meta['tags'] == ['online']",
            ]
        )
        held_lines.extend(
            [
                "from inventory.reporting import build_invoice",
                "def test_invoice_non_vip_and_empty():",
                "    inv = build_invoice([], is_vip=False)",
                "    assert inv['total'] == 0.0",
            ]
        )
    if difficulty >= 5:
        vis_lines.extend(
            [
                "from inventory.audit import summarize_invoices",
                "def test_audit_summary():",
                "    s = summarize_invoices([{'total': 10.50}, {'total': 11.00}])",
                "    assert s['avg_total'] == 10.75",
            ]
        )
        held_lines.extend(
            [
                "from inventory.audit import summarize_invoices",
                "def test_audit_empty():",
                "    assert summarize_invoices([]) == {'count': 0, 'revenue': 0.0, 'avg_total': 0.0}",
            ]
        )

    visible_tests = {"tests/test_visible.py": "\n".join(vis_lines) + "\n"}
    held_out_tests = {"tests/test_held_out.py": "\n".join(held_lines) + "\n"}
    expected_tests = sum(
        src.count("\ndef test_") + (1 if src.startswith("def test_") else 0)
        for src in (*visible_tests.values(), *held_out_tests.values())
    )
    return GeneratedRepo(
        domain="inventory",
        difficulty=difficulty,
        golden_files=golden_all,
        buggy_files=buggy_files,
        visible_tests=visible_tests,
        held_out_tests=held_out_tests,
        injections=injections,
        expected_total_tests=expected_tests,
    )


def _build_ratelimit_repo(rng: random.Random, difficulty: int) -> GeneratedRepo:
    capacity = rng.choice([4, 5, 6])
    refill_rate = rng.choice([0.5, 1.5, 2.5])
    window_sec = rng.choice([10, 15, 20])
    max_req = rng.choice([3, 4, 5])

    window_py = f'''"""Sliding window rate limit helpers."""

from __future__ import annotations

WINDOW_SEC = {window_sec}
MAX_REQUESTS = {max_req}


def prune_expired(timestamps: list[float], now: float, window: float = WINDOW_SEC) -> list[float]:
    """Keep timestamps strictly within (now - window, now]."""
    cutoff = now - window
    return [ts for ts in timestamps if ts > cutoff]


def allow_window_request(timestamps: list[float], now: float, limit: int = MAX_REQUESTS) -> bool:
    """Return True if adding a request at `now` stays within `limit`."""
    active = prune_expired(timestamps, now)
    if len(active) >= limit:
        return False
    timestamps.append(now)
    return True
'''

    bucket_py = f'''"""Token bucket rate limiter."""

from __future__ import annotations

DEFAULT_CAP = {capacity}
REFILL_PER_SEC = {refill_rate}


def refill_tokens(current: float, elapsed: float, rate: float = REFILL_PER_SEC, cap: int = DEFAULT_CAP) -> float:
    """Refill tokens over `elapsed` seconds up to `cap`."""
    if elapsed <= 0 or cap <= 0:
        return max(0.0, min(float(cap), current))
    added = elapsed * rate
    return min(float(cap), current + added)
'''

    policy_py = '''"""Per-route rate limit policies."""

from __future__ import annotations


def register_rule(
    route: str,
    limit: int,
    rules: dict[str, int] | None = None,
) -> dict[str, int]:
    """Register a route limit into `rules` (or a new dict if omitted)."""
    if rules is None:
        rules = {}
    if limit > 0:
        rules[route] = limit
    return rules


def effective_limit(base_limit: int, burst: int) -> int:
    """Compute effective limit with burst allowance."""
    return max(0, base_limit + burst)


def strict_limit(base_limit: int, penalty: int) -> int:
    """Compute reduced limit under throttle penalty."""
    return max(0, base_limit - penalty)
'''

    tracker_py = '''"""Client policy tracker isolating nested route config."""

from __future__ import annotations

import copy
from typing import Any

from ratelimit.policy import effective_limit


def create_client_state(
    client_id: str,
    base_limit: int,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create isolated client state from `config`."""
    cfg = copy.deepcopy(config) if config is not None else {"routes": []}
    cfg.setdefault("routes", [])
    cfg["routes"].append(client_id)
    return {
        "client_id": client_id,
        "limit": effective_limit(base_limit, 2),
        "config": cfg,
    }
'''

    metrics_py = '''"""Rate limiter utilization metrics."""

from __future__ import annotations


def acceptance_ratio(accepted: int, rejected: int) -> float:
    """Compute fraction of accepted requests in [0.0, 1.0]."""
    total = accepted + rejected
    if total <= 0:
        return 0.0
    return round(accepted / total, 4)
'''

    golden_all = {
        "ratelimit/window.py": window_py,
        "ratelimit/bucket.py": bucket_py,
    }
    if difficulty >= 2:
        golden_all["ratelimit/policy.py"] = policy_py
    if difficulty >= 3:
        golden_all["ratelimit/tracker.py"] = tracker_py
    if difficulty >= 5:
        golden_all["ratelimit/metrics.py"] = metrics_py

    candidates = [
        BugInjection(
            bug_id="rl_off_by_one",
            category="off_by_one",
            file_rel="ratelimit/window.py",
            fixed_snippet="    if len(active) >= limit:",
            buggy_snippet="    if len(active) > limit:",
            min_difficulty=1,
            description="Allows one extra request beyond `limit`.",
        ),
        BugInjection(
            bug_id="rl_wrong_op",
            category="wrong_operator",
            file_rel="ratelimit/bucket.py",
            fixed_snippet="    return min(float(cap), current + added)",
            buggy_snippet="    return max(float(cap), current + added)",
            min_difficulty=1,
            description="Uses max instead of min, exceeding bucket capacity.",
        ),
        BugInjection(
            bug_id="rl_mutable_default",
            category="mutable_default_arg",
            file_rel="ratelimit/policy.py",
            fixed_snippet='    rules: dict[str, int] | None = None,\n) -> dict[str, int]:\n    """Register a route limit into `rules` (or a new dict if omitted)."""\n    if rules is None:\n        rules = {}',
            buggy_snippet='    rules: dict[str, int] = {},\n) -> dict[str, int]:\n    """Register a route limit into `rules` (or a new dict if omitted)."""',
            min_difficulty=2,
            description="Mutable default rules dict leaked across registrations.",
        ),
    ]
    if difficulty >= 3:
        candidates.extend(
            [
                BugInjection(
                    bug_id="rl_wrong_import",
                    category="wrong_import",
                    file_rel="ratelimit/tracker.py",
                    fixed_snippet="from ratelimit.policy import effective_limit",
                    buggy_snippet="from ratelimit.policy import strict_limit as effective_limit",
                    min_difficulty=3,
                    description="Imports strict_limit instead of effective_limit.",
                ),
                BugInjection(
                    bug_id="rl_shallow_copy",
                    category="shallow_copy_mutation",
                    file_rel="ratelimit/tracker.py",
                    fixed_snippet='    cfg = copy.deepcopy(config) if config is not None else {"routes": []}',
                    buggy_snippet='    cfg = dict(config) if config is not None else {"routes": []}',
                    min_difficulty=4,
                    description="Shallow copy mutates caller config routes list.",
                ),
            ]
        )
    if difficulty >= 4:
        candidates.append(
            BugInjection(
                bug_id="rl_int_div",
                category="integer_division",
                file_rel="ratelimit/bucket.py",
                fixed_snippet="    added = elapsed * rate",
                buggy_snippet="    added = float(int(elapsed) // int(max(1, rate)))",
                min_difficulty=4,
                description="Truncates fractional token refill math.",
            )
        )
    if difficulty >= 5:
        candidates.append(
            BugInjection(
                bug_id="rl_missing_edge",
                category="missing_edge_case",
                file_rel="ratelimit/metrics.py",
                fixed_snippet="    if total <= 0:\n        return 0.0\n    return round(accepted / total, 4)",
                buggy_snippet="    return round(accepted / total, 4)",
                min_difficulty=5,
                description="ZeroDivisionError when total requests is 0.",
            )
        )

    injections = _select_by_difficulty(
        rng, difficulty, candidates, _bug_count_for_difficulty(difficulty)
    )
    buggy_files = apply_bug_injections(golden_all, injections)

    vis_lines = [
        "from ratelimit.window import allow_window_request, MAX_REQUESTS, WINDOW_SEC",
        "from ratelimit.bucket import refill_tokens, DEFAULT_CAP, REFILL_PER_SEC",
        "",
        "def test_window_cap():",
        "    ts = []",
        "    for i in range(MAX_REQUESTS):",
        "        assert allow_window_request(ts, float(i)) is True",
        "    assert allow_window_request(ts, float(MAX_REQUESTS)) is False",
        "",
        "def test_bucket_refill():",
        "    assert refill_tokens(float(DEFAULT_CAP), 10.0) == float(DEFAULT_CAP)",
        "    assert refill_tokens(0.0, 2.0, rate=REFILL_PER_SEC, cap=100) == 2.0 * REFILL_PER_SEC",
    ]
    held_lines = [
        "from ratelimit.window import allow_window_request, prune_expired, MAX_REQUESTS, WINDOW_SEC",
        "from ratelimit.bucket import refill_tokens",
        "",
        "def test_window_expiry_boundary():",
        "    kept = prune_expired([0.0, 1.0, float(WINDOW_SEC)], float(WINDOW_SEC))",
        "    assert kept == [1.0, float(WINDOW_SEC)]",
        "    assert refill_tokens(1.0, -5.0) == 1.0",
    ]
    if difficulty >= 2:
        vis_lines.extend(
            [
                "from ratelimit.policy import register_rule",
                "def test_policy_isolation():",
                "    r1 = register_rule('/a', 5)",
                "    r2 = register_rule('/b', 10)",
                "    assert r1 == {'/a': 5} and r2 == {'/b': 10}",
            ]
        )
        held_lines.extend(
            [
                "from ratelimit.policy import register_rule",
                "def test_policy_non_positive():",
                "    assert register_rule('/bad', 0) == {}",
            ]
        )
    if difficulty >= 3:
        vis_lines.extend(
            [
                "from ratelimit.tracker import create_client_state",
                "def test_tracker_isolation_and_limit():",
                "    base = {'routes': ['root']}",
                "    st = create_client_state('c1', 5, base)",
                "    assert st['limit'] == 7",
                "    assert base['routes'] == ['root']",
            ]
        )
        held_lines.extend(
            [
                "from ratelimit.tracker import create_client_state",
                "def test_tracker_default_config():",
                "    st = create_client_state('c2', 3)",
                "    assert st['config']['routes'] == ['c2']",
            ]
        )
    if difficulty >= 5:
        vis_lines.extend(
            [
                "from ratelimit.metrics import acceptance_ratio",
                "def test_metrics_zero():",
                "    assert acceptance_ratio(0, 0) == 0.0",
            ]
        )
        held_lines.extend(
            [
                "from ratelimit.metrics import acceptance_ratio",
                "def test_metrics_ratio():",
                "    assert acceptance_ratio(3, 1) == 0.75",
            ]
        )

    visible_tests = {"tests/test_visible.py": "\n".join(vis_lines) + "\n"}
    held_out_tests = {"tests/test_held_out.py": "\n".join(held_lines) + "\n"}
    expected_tests = sum(
        src.count("\ndef test_") + (1 if src.startswith("def test_") else 0)
        for src in (*visible_tests.values(), *held_out_tests.values())
    )
    return GeneratedRepo(
        domain="ratelimit",
        difficulty=difficulty,
        golden_files=golden_all,
        buggy_files=buggy_files,
        visible_tests=visible_tests,
        held_out_tests=held_out_tests,
        injections=injections,
        expected_total_tests=expected_tests,
    )


def _build_textproc_repo(rng: random.Random, difficulty: int) -> GeneratedRepo:
    min_len = rng.choice([2, 3, 4])
    top_k = rng.choice([2, 3])
    sw = rng.choice(["the", "and", "for"])

    tokenizer_py = f'''"""Tokenization and normalization utilities."""

from __future__ import annotations

MIN_TOKEN_LEN = {min_len}


def normalize_strict(text: str) -> str:
    """Lowercase and strip punctuation from outer edges."""
    return text.strip().lower().strip(".,!?;:")


def normalize_loose(text: str) -> str:
    """Collapse internal whitespace without lowercasing."""
    return " ".join(text.split())


def tokenize(text: str, min_len: int = MIN_TOKEN_LEN) -> list[str]:
    """Split text into normalized tokens with length >= `min_len`."""
    if not text or not text.strip():
        return []
    tokens = [normalize_strict(part) for part in text.split()]
    return [tok for tok in tokens if len(tok) >= min_len]
'''

    stats_py = f'''"""Token frequency and n-gram statistics."""

from __future__ import annotations

from collections import Counter

DEFAULT_TOP_K = {top_k}


def top_k_words(tokens: list[str], k: int = DEFAULT_TOP_K) -> list[tuple[str, int]]:
    """Return top `k` (word, count) pairs sorted by count desc then word asc."""
    if k <= 0 or not tokens:
        return []
    counts = Counter(tokens)
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return ordered[:k]


def make_bigrams(tokens: list[str]) -> list[tuple[str, str]]:
    """Return consecutive 2-word tuples."""
    if len(tokens) < 2:
        return []
    return [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]
'''

    filters_py = f'''"""Stopword filtering and registry helpers."""

from __future__ import annotations

DEFAULT_STOPWORD = {sw!r}


def register_stopword(
    word: str,
    stopwords: list[str] | None = None,
) -> list[str]:
    """Append normalized `word` to `stopwords` (creating a fresh list if omitted)."""
    if stopwords is None:
        stopwords = []
    cleaned = word.strip().lower()
    if cleaned and cleaned not in stopwords:
        stopwords.append(cleaned)
    return stopwords


def filter_stopwords(
    tokens: list[str],
    extra: list[str] | None = None,
) -> list[str]:
    """Remove DEFAULT_STOPWORD and `extra` stopwords from `tokens`."""
    if extra is None:
        extra = []
    banned = {{DEFAULT_STOPWORD, *extra}}
    return [t for t in tokens if t not in banned]
'''

    pipeline_py = '''"""End-to-end text analysis pipeline."""

from __future__ import annotations

import copy
from typing import Any

from textproc.filters import filter_stopwords
from textproc.stats import top_k_words
from textproc.tokenizer import tokenize


def run_pipeline(
    text: str,
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tokenize, filter, and summarize text without mutating caller config."""
    cfg = copy.deepcopy(config) if config is not None else {"extra_stops": [], "k": 3}
    cfg.setdefault("extra_stops", [])
    toks = tokenize(text)
    filtered = filter_stopwords(toks, extra=list(cfg["extra_stops"]))
    cfg["extra_stops"].append("__processed__")
    return {
        "tokens": filtered,
        "top": top_k_words(filtered, k=int(cfg.get("k", 3))),
        "config": cfg,
    }
'''

    formatter_py = '''"""Compact summary string formatting."""

from __future__ import annotations


def avg_token_length(tokens: list[str]) -> float:
    """Return mean token length, or 0.0 for empty token lists."""
    if not tokens:
        return 0.0
    return round(sum(len(t) for t in tokens) / len(tokens), 2)
'''

    golden_all = {
        "textproc/tokenizer.py": tokenizer_py,
        "textproc/stats.py": stats_py,
    }
    if difficulty >= 2:
        golden_all["textproc/filters.py"] = filters_py
    if difficulty >= 3:
        golden_all["textproc/pipeline.py"] = pipeline_py
    if difficulty >= 5:
        golden_all["textproc/formatter.py"] = formatter_py

    candidates = [
        BugInjection(
            bug_id="tp_off_by_one",
            category="off_by_one",
            file_rel="textproc/tokenizer.py",
            fixed_snippet="    return [tok for tok in tokens if len(tok) >= min_len]",
            buggy_snippet="    return [tok for tok in tokens if len(tok) > min_len]",
            min_difficulty=1,
            description="Drops tokens whose length equals min_len.",
        ),
        BugInjection(
            bug_id="tp_wrong_op",
            category="wrong_operator",
            file_rel="textproc/stats.py",
            fixed_snippet="    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))",
            buggy_snippet="    ordered = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))",
            min_difficulty=1,
            description="Sorts ascending instead of descending by frequency.",
        ),
        BugInjection(
            bug_id="tp_mutable_default",
            category="mutable_default_arg",
            file_rel="textproc/filters.py",
            fixed_snippet='    stopwords: list[str] | None = None,\n) -> list[str]:\n    """Append normalized `word` to `stopwords` (creating a fresh list if omitted)."""\n    if stopwords is None:\n        stopwords = []',
            buggy_snippet='    stopwords: list[str] = [],\n) -> list[str]:\n    """Append normalized `word` to `stopwords` (creating a fresh list if omitted)."""',
            min_difficulty=2,
            description="Mutable default stopwords list leaked across calls.",
        ),
    ]
    if difficulty >= 3:
        candidates.extend(
            [
                BugInjection(
                    bug_id="tp_wrong_import",
                    category="wrong_import",
                    file_rel="textproc/pipeline.py",
                    fixed_snippet="from textproc.stats import top_k_words\nfrom textproc.tokenizer import tokenize",
                    buggy_snippet="from textproc.stats import make_bigrams as top_k_words\nfrom textproc.tokenizer import tokenize",
                    min_difficulty=3,
                    description="Imports make_bigrams instead of top_k_words.",
                ),
                BugInjection(
                    bug_id="tp_shallow_copy",
                    category="shallow_copy_mutation",
                    file_rel="textproc/pipeline.py",
                    fixed_snippet='    cfg = copy.deepcopy(config) if config is not None else {"extra_stops": [], "k": 3}',
                    buggy_snippet='    cfg = dict(config) if config is not None else {"extra_stops": [], "k": 3}',
                    min_difficulty=4,
                    description="Shallow copy mutates caller extra_stops list.",
                ),
            ]
        )
    if difficulty >= 5:
        candidates.append(
            BugInjection(
                bug_id="tp_missing_edge",
                category="missing_edge_case",
                file_rel="textproc/formatter.py",
                fixed_snippet="    if not tokens:\n        return 0.0\n    return round(sum(len(t) for t in tokens) / len(tokens), 2)",
                buggy_snippet="    return round(sum(len(t) for t in tokens) / len(tokens), 2)",
                min_difficulty=5,
                description="ZeroDivisionError on empty token list.",
            )
        )

    injections = _select_by_difficulty(
        rng, difficulty, candidates, _bug_count_for_difficulty(difficulty)
    )
    buggy_files = apply_bug_injections(golden_all, injections)

    exact_word = "a" * min_len
    long_word = "alpha"
    vis_lines = [
        "from textproc.tokenizer import tokenize, MIN_TOKEN_LEN",
        "from textproc.stats import top_k_words, make_bigrams",
        "",
        "def test_tokenize_min_len():",
        f"    toks = tokenize('{exact_word} {long_word}!')",
        f"    assert {exact_word!r} in toks and {long_word!r} in toks",
        "",
        "def test_top_k_order():",
        "    res = top_k_words(['beta', 'alpha', 'beta', 'gamma', 'beta'], k=2)",
        "    assert res[0] == ('beta', 3)",
    ]
    held_lines = [
        "from textproc.tokenizer import tokenize",
        "from textproc.stats import top_k_words, make_bigrams",
        "",
        "def test_textproc_empty():",
        "    assert tokenize('   ') == []",
        "    assert top_k_words([], k=2) == []",
        "    assert make_bigrams(['only']) == []",
    ]
    if difficulty >= 2:
        vis_lines.extend(
            [
                "from textproc.filters import filter_stopwords, register_stopword, DEFAULT_STOPWORD",
                "def test_stopword_filter_and_registry():",
                "    s1 = register_stopword('foo')",
                "    s2 = register_stopword('bar')",
                "    assert s1 == ['foo'] and s2 == ['bar']",
                "    out = filter_stopwords([DEFAULT_STOPWORD, 'keep', 'drop'], extra=['drop'])",
                "    assert out == ['keep']",
            ]
        )
        held_lines.extend(
            [
                "from textproc.filters import filter_stopwords",
                "def test_stopword_empty():",
                "    assert filter_stopwords([]) == []",
            ]
        )
    if difficulty >= 3:
        vis_lines.extend(
            [
                "from textproc.pipeline import run_pipeline",
                "def test_pipeline_normalization_and_immutability():",
                "    cfg = {'extra_stops': ['noise'], 'k': 2}",
                "    out = run_pipeline('  ALPHA noise ALPHA!!  ', config=cfg)",
                "    assert out['tokens'] == ['alpha', 'alpha']",
                "    assert out['top'] == [('alpha', 2)]",
                "    assert cfg['extra_stops'] == ['noise']",
            ]
        )
        held_lines.extend(
            [
                "from textproc.pipeline import run_pipeline",
                "def test_pipeline_empty():",
                "    out = run_pipeline('')",
                "    assert out['tokens'] == []",
            ]
        )
    if difficulty >= 5:
        vis_lines.extend(
            [
                "from textproc.formatter import avg_token_length",
                "def test_formatter_empty():",
                "    assert avg_token_length([]) == 0.0",
            ]
        )
        held_lines.extend(
            [
                "from textproc.formatter import avg_token_length",
                "def test_formatter_mean():",
                "    assert avg_token_length(['hi', 'abcd']) == 3.0",
            ]
        )

    visible_tests = {"tests/test_visible.py": "\n".join(vis_lines) + "\n"}
    held_out_tests = {"tests/test_held_out.py": "\n".join(held_lines) + "\n"}
    expected_tests = sum(
        src.count("\ndef test_") + (1 if src.startswith("def test_") else 0)
        for src in (*visible_tests.values(), *held_out_tests.values())
    )
    return GeneratedRepo(
        domain="textproc",
        difficulty=difficulty,
        golden_files=golden_all,
        buggy_files=buggy_files,
        visible_tests=visible_tests,
        held_out_tests=held_out_tests,
        injections=injections,
        expected_total_tests=expected_tests,
    )


def _build_scheduler_repo(rng: random.Random, difficulty: int) -> GeneratedRepo:
    max_daily = rng.choice([120, 180, 240])
    buffer_min = rng.choice([5, 10])

    intervals_py = '''"""Time interval overlap and duration utilities."""

from __future__ import annotations


def intervals_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    """Return True if half-open intervals [a_start, a_end) and [b_start, b_end) overlap."""
    return a_start < b_end and b_start < a_end


def total_duration(intervals: list[tuple[int, int]]) -> int:
    """Sum positive durations across intervals."""
    return sum(max(0, end - start) for start, end in intervals)
'''

    queue_py = '''"""Task queue helpers."""

from __future__ import annotations


def enqueue_task(
    name: str,
    duration: int,
    queue: list[tuple[str, int]] | None = None,
) -> list[tuple[str, int]]:
    """Append valid task to `queue`, creating a new list if omitted."""
    if queue is None:
        queue = []
    if duration > 0:
        queue.append((name, duration))
    return queue
'''

    planner_py = f'''"""Greedy daily slot planner."""

from __future__ import annotations

MAX_DAILY_MIN = {max_daily}
BUFFER_MIN = {buffer_min}


def sort_by_priority_desc(tasks: list[dict[str, int | str]]) -> list[dict[str, int | str]]:
    """Sort tasks highest priority first, tie-breaking by shorter duration."""
    return sorted(tasks, key=lambda t: (-int(t["priority"]), int(t["duration"])))


def sort_by_duration_asc(tasks: list[dict[str, int | str]]) -> list[dict[str, int | str]]:
    """Sort tasks shortest duration first."""
    return sorted(tasks, key=lambda t: int(t["duration"]))
'''

    summary_py = '''"""Schedule builder preserving caller metadata."""

from __future__ import annotations

import copy
from typing import Any

from jobsched.intervals import total_duration
from jobsched.planner import MAX_DAILY_MIN, sort_by_priority_desc


def build_schedule(
    tasks: list[dict[str, Any]],
    *,
    budget_min: int = MAX_DAILY_MIN,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select tasks greedily within `budget_min` without mutating caller `meta`."""
    meta_copy = copy.deepcopy(meta) if meta is not None else {"scheduled_names": []}
    meta_copy.setdefault("scheduled_names", [])
    ordered = sort_by_priority_desc(tasks)
    chosen: list[tuple[int, int]] = []
    cursor = 0
    for task in ordered:
        dur = int(task["duration"])
        if dur <= 0:
            continue
        if cursor + dur <= budget_min:
            chosen.append((cursor, cursor + dur))
            meta_copy["scheduled_names"].append(task["name"])
            cursor += dur
    return {
        "slots": chosen,
        "used_min": total_duration(chosen),
        "meta": meta_copy,
    }
'''

    metrics_py = '''"""Schedule utilization statistics."""

from __future__ import annotations


def utilization(used_min: int, budget_min: int) -> float:
    """Compute fraction of budget used."""
    if budget_min <= 0:
        return 0.0
    return round(used_min / budget_min, 4)
'''

    golden_all = {
        "jobsched/intervals.py": intervals_py,
        "jobsched/queue.py": queue_py,
    }
    if difficulty >= 2:
        golden_all["jobsched/planner.py"] = planner_py
    if difficulty >= 3:
        golden_all["jobsched/summary.py"] = summary_py
    if difficulty >= 5:
        golden_all["jobsched/metrics.py"] = metrics_py

    candidates = [
        BugInjection(
            bug_id="sch_off_by_one",
            category="off_by_one",
            file_rel="jobsched/intervals.py",
            fixed_snippet="    return a_start < b_end and b_start < a_end",
            buggy_snippet="    return a_start <= b_end and b_start <= a_end",
            min_difficulty=1,
            description="Treats back-to-back touching intervals as overlapping.",
        ),
        BugInjection(
            bug_id="sch_mutable_default",
            category="mutable_default_arg",
            file_rel="jobsched/queue.py",
            fixed_snippet='    queue: list[tuple[str, int]] | None = None,\n) -> list[tuple[str, int]]:\n    """Append valid task to `queue`, creating a new list if omitted."""\n    if queue is None:\n        queue = []',
            buggy_snippet='    queue: list[tuple[str, int]] = [],\n) -> list[tuple[str, int]]:\n    """Append valid task to `queue`, creating a new list if omitted."""',
            min_difficulty=1,
            description="Mutable default queue list shared across calls.",
        ),
        BugInjection(
            bug_id="sch_wrong_op",
            category="wrong_operator",
            file_rel="jobsched/planner.py",
            fixed_snippet='    return sorted(tasks, key=lambda t: (-int(t["priority"]), int(t["duration"])))',
            buggy_snippet='    return sorted(tasks, key=lambda t: (int(t["priority"]), int(t["duration"])))',
            min_difficulty=2,
            description="Sorts lowest priority first instead of highest.",
        ),
    ]
    if difficulty >= 3:
        candidates.extend(
            [
                BugInjection(
                    bug_id="sch_wrong_import",
                    category="wrong_import",
                    file_rel="jobsched/summary.py",
                    fixed_snippet="from jobsched.planner import MAX_DAILY_MIN, sort_by_priority_desc",
                    buggy_snippet="from jobsched.planner import MAX_DAILY_MIN, sort_by_duration_asc as sort_by_priority_desc",
                    min_difficulty=3,
                    description="Imports duration sorter instead of priority sorter.",
                ),
                BugInjection(
                    bug_id="sch_shallow_copy",
                    category="shallow_copy_mutation",
                    file_rel="jobsched/summary.py",
                    fixed_snippet='    meta_copy = copy.deepcopy(meta) if meta is not None else {"scheduled_names": []}',
                    buggy_snippet='    meta_copy = dict(meta) if meta is not None else {"scheduled_names": []}',
                    min_difficulty=4,
                    description="Shallow copy mutates caller scheduled_names list.",
                ),
            ]
        )
    if difficulty >= 5:
        candidates.append(
            BugInjection(
                bug_id="sch_missing_edge",
                category="missing_edge_case",
                file_rel="jobsched/metrics.py",
                fixed_snippet="    if budget_min <= 0:\n        return 0.0\n    return round(used_min / budget_min, 4)",
                buggy_snippet="    return round(used_min / budget_min, 4)",
                min_difficulty=5,
                description="ZeroDivisionError when budget_min <= 0.",
            )
        )

    injections = _select_by_difficulty(
        rng, difficulty, candidates, _bug_count_for_difficulty(difficulty)
    )
    buggy_files = apply_bug_injections(golden_all, injections)

    vis_lines = [
        "from jobsched.intervals import intervals_overlap, total_duration",
        "from jobsched.queue import enqueue_task",
        "",
        "def test_adjacent_intervals_no_overlap():",
        "    assert intervals_overlap(0, 10, 10, 20) is False",
        "    assert intervals_overlap(0, 15, 10, 20) is True",
        "",
        "def test_queue_isolation():",
        "    q1 = enqueue_task('a', 15)",
        "    q2 = enqueue_task('b', 30)",
        "    assert q1 == [('a', 15)] and q2 == [('b', 30)]",
    ]
    held_lines = [
        "from jobsched.intervals import total_duration",
        "from jobsched.queue import enqueue_task",
        "",
        "def test_empty_queue_and_duration():",
        "    assert enqueue_task('noop', 0) == []",
        "    assert total_duration([(0, 10), (10, 25)]) == 25",
    ]
    if difficulty >= 2:
        vis_lines.extend(
            [
                "from jobsched.planner import sort_by_priority_desc",
                "def test_priority_order():",
                "    ordered = sort_by_priority_desc([{'name': 'low', 'priority': 1, 'duration': 5}, {'name': 'high', 'priority': 10, 'duration': 20}])",
                "    assert ordered[0]['name'] == 'high'",
            ]
        )
        held_lines.extend(
            [
                "from jobsched.planner import sort_by_priority_desc",
                "def test_priority_tiebreak():",
                "    ordered = sort_by_priority_desc([{'name': 'long', 'priority': 5, 'duration': 30}, {'name': 'short', 'priority': 5, 'duration': 10}])",
                "    assert ordered[0]['name'] == 'short'",
            ]
        )
    if difficulty >= 3:
        vis_lines.extend(
            [
                "from jobsched.summary import build_schedule",
                "def test_build_schedule_priority_and_meta():",
                "    meta = {'scheduled_names': ['seed']}",
                "    res = build_schedule([{'name': 'low', 'priority': 1, 'duration': 10}, {'name': 'hi', 'priority': 9, 'duration': 50}], budget_min=55, meta=meta)",
                "    assert res['meta']['scheduled_names'] == ['seed', 'hi']",
                "    assert meta['scheduled_names'] == ['seed']",
            ]
        )
        held_lines.extend(
            [
                "from jobsched.summary import build_schedule",
                "def test_build_schedule_empty():",
                "    res = build_schedule([], budget_min=60)",
                "    assert res['used_min'] == 0",
            ]
        )
    if difficulty >= 5:
        vis_lines.extend(
            [
                "from jobsched.metrics import utilization",
                "def test_utilization_zero_budget():",
                "    assert utilization(0, 0) == 0.0",
            ]
        )
        held_lines.extend(
            [
                "from jobsched.metrics import utilization",
                "def test_utilization_normal():",
                "    assert utilization(30, 120) == 0.25",
            ]
        )

    visible_tests = {"tests/test_visible.py": "\n".join(vis_lines) + "\n"}
    held_out_tests = {"tests/test_held_out.py": "\n".join(held_lines) + "\n"}
    expected_tests = sum(
        src.count("\ndef test_") + (1 if src.startswith("def test_") else 0)
        for src in (*visible_tests.values(), *held_out_tests.values())
    )
    return GeneratedRepo(
        domain="scheduler",
        difficulty=difficulty,
        golden_files=golden_all,
        buggy_files=buggy_files,
        visible_tests=visible_tests,
        held_out_tests=held_out_tests,
        injections=injections,
        expected_total_tests=expected_tests,
    )


def _build_ledger_repo(rng: random.Random, difficulty: int) -> GeneratedRepo:
    fee_bps = rng.choice([100, 150, 250])
    overdraft = rng.choice([50, 100])

    entries_py = f'''"""Ledger entry normalization and balance math."""

from __future__ import annotations

OVERDRAFT_LIMIT = {overdraft}.0


def net_change(credits: list[float], debits: list[float]) -> float:
    """Compute credits minus debits."""
    return round(sum(credits) - sum(debits), 2)


def can_withdraw(balance: float, amount: float, limit: float = OVERDRAFT_LIMIT) -> bool:
    """Return True if withdrawal keeps balance >= -limit."""
    if amount < 0:
        return False
    return (balance - amount) >= -limit
'''

    rules_py = f'''"""Fee calculation rules."""

from __future__ import annotations

FEE_BPS = {fee_bps}


def compute_net_fee(amount: float) -> float:
    """Compute basis-point fee using floating-point division."""
    if amount <= 0:
        return 0.0
    return round(amount * (FEE_BPS / 10000.0), 2)


def compute_gross_bonus(amount: float) -> float:
    """Compute promotional 5% bonus."""
    if amount <= 0:
        return 0.0
    return round(amount * 0.05, 2)
'''

    book_py = '''"""Account book operations."""

from __future__ import annotations


def record_tag(
    tx_id: str,
    tags: list[str] | None = None,
) -> list[str]:
    """Attach a transaction tag to a list (fresh if omitted)."""
    if tags is None:
        tags = []
    tags.append(tx_id)
    return tags
'''

    reconcile_py = '''"""Ledger reconciliation snapshot builder."""

from __future__ import annotations

import copy
from typing import Any

from ledger.entries import net_change
from ledger.rules import compute_net_fee


def reconcile_account(
    credits: list[float],
    debits: list[float],
    *,
    snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reconcile net balance minus fee without mutating caller `snapshot`."""
    snap = copy.deepcopy(snapshot) if snapshot is not None else {"notes": []}
    snap.setdefault("notes", [])
    net = net_change(credits, debits)
    fee = compute_net_fee(sum(credits))
    final_bal = round(net - fee, 2)
    snap["notes"].append(f"bal={final_bal}")
    return {"net": net, "fee": fee, "final_balance": final_bal, "snapshot": snap}
'''

    exporter_py = '''"""Statement batch slicing."""

from __future__ import annotations


def recent_entries(entries: list[str], limit: int) -> list[str]:
    """Return up to the last `limit` entries."""
    if limit <= 0 or not entries:
        return []
    return entries[-limit:]
'''

    golden_all = {
        "ledger/entries.py": entries_py,
        "ledger/rules.py": rules_py,
    }
    if difficulty >= 2:
        golden_all["ledger/book.py"] = book_py
    if difficulty >= 3:
        golden_all["ledger/reconcile.py"] = reconcile_py
    if difficulty >= 5:
        golden_all["ledger/exporter.py"] = exporter_py

    candidates = [
        BugInjection(
            bug_id="ldg_wrong_op",
            category="wrong_operator",
            file_rel="ledger/entries.py",
            fixed_snippet="    return round(sum(credits) - sum(debits), 2)",
            buggy_snippet="    return round(sum(credits) + sum(debits), 2)",
            min_difficulty=1,
            description="Adds debits instead of subtracting them.",
        ),
        BugInjection(
            bug_id="ldg_int_div",
            category="integer_division",
            file_rel="ledger/rules.py",
            fixed_snippet="    return round(amount * (FEE_BPS / 10000.0), 2)",
            buggy_snippet="    return round(amount * (FEE_BPS // 10000), 2)",
            min_difficulty=1,
            description="Integer division zeroes out basis-point fee.",
        ),
        BugInjection(
            bug_id="ldg_mutable_default",
            category="mutable_default_arg",
            file_rel="ledger/book.py",
            fixed_snippet='    tags: list[str] | None = None,\n) -> list[str]:\n    """Attach a transaction tag to a list (fresh if omitted)."""\n    if tags is None:\n        tags = []',
            buggy_snippet='    tags: list[str] = [],\n) -> list[str]:\n    """Attach a transaction tag to a list (fresh if omitted)."""',
            min_difficulty=2,
            description="Mutable default tags list shared across calls.",
        ),
    ]
    if difficulty >= 3:
        candidates.extend(
            [
                BugInjection(
                    bug_id="ldg_wrong_import",
                    category="wrong_import",
                    file_rel="ledger/reconcile.py",
                    fixed_snippet="from ledger.rules import compute_net_fee",
                    buggy_snippet="from ledger.rules import compute_gross_bonus as compute_net_fee",
                    min_difficulty=3,
                    description="Imports gross bonus instead of net fee.",
                ),
                BugInjection(
                    bug_id="ldg_shallow_copy",
                    category="shallow_copy_mutation",
                    file_rel="ledger/reconcile.py",
                    fixed_snippet='    snap = copy.deepcopy(snapshot) if snapshot is not None else {"notes": []}',
                    buggy_snippet='    snap = dict(snapshot) if snapshot is not None else {"notes": []}',
                    min_difficulty=4,
                    description="Shallow copy mutates caller snapshot notes list.",
                ),
            ]
        )
    if difficulty >= 5:
        candidates.append(
            BugInjection(
                bug_id="ldg_off_by_one",
                category="off_by_one",
                file_rel="ledger/exporter.py",
                fixed_snippet="    return entries[-limit:]",
                buggy_snippet="    return entries[-(limit - 1):] if limit > 1 else []",
                min_difficulty=5,
                description="Returns one fewer entry than requested limit.",
            )
        )

    injections = _select_by_difficulty(
        rng, difficulty, candidates, _bug_count_for_difficulty(difficulty)
    )
    buggy_files = apply_bug_injections(golden_all, injections)

    vis_lines = [
        "from ledger.entries import net_change, can_withdraw, OVERDRAFT_LIMIT",
        "from ledger.rules import compute_net_fee, FEE_BPS",
        "",
        "def test_net_change_and_fee():",
        "    assert net_change([100.0], [35.0]) == 65.0",
        "    assert compute_net_fee(1000.0) == round(1000.0 * (FEE_BPS / 10000.0), 2)",
    ]
    held_lines = [
        "from ledger.entries import can_withdraw, OVERDRAFT_LIMIT",
        "from ledger.rules import compute_net_fee",
        "",
        "def test_overdraft_and_zero_fee():",
        "    assert can_withdraw(0.0, OVERDRAFT_LIMIT) is True",
        "    assert can_withdraw(0.0, OVERDRAFT_LIMIT + 1.0) is False",
        "    assert compute_net_fee(-5.0) == 0.0",
    ]
    if difficulty >= 2:
        vis_lines.extend(
            [
                "from ledger.book import record_tag",
                "def test_record_tag_isolation():",
                "    t1 = record_tag('tx1')",
                "    t2 = record_tag('tx2')",
                "    assert t1 == ['tx1'] and t2 == ['tx2']",
            ]
        )
        held_lines.extend(
            [
                "from ledger.book import record_tag",
                "def test_record_tag_explicit():",
                "    acc = ['a']",
                "    assert record_tag('b', acc) == ['a', 'b']",
            ]
        )
    if difficulty >= 3:
        vis_lines.extend(
            [
                "from ledger.reconcile import reconcile_account",
                "def test_reconcile_fee_and_snapshot():",
                "    snap = {'notes': ['init']}",
                "    out = reconcile_account([1000.0], [200.0], snapshot=snap)",
                "    assert out['fee'] == round(1000.0 * (FEE_BPS / 10000.0), 2)",
                "    assert snap['notes'] == ['init']",
            ]
        )
        held_lines.extend(
            [
                "from ledger.reconcile import reconcile_account",
                "def test_reconcile_empty():",
                "    out = reconcile_account([], [])",
                "    assert out['final_balance'] == 0.0",
            ]
        )
    if difficulty >= 5:
        vis_lines.extend(
            [
                "from ledger.exporter import recent_entries",
                "def test_recent_entries_exact():",
                "    assert recent_entries(['a', 'b', 'c'], 2) == ['b', 'c']",
            ]
        )
        held_lines.extend(
            [
                "from ledger.exporter import recent_entries",
                "def test_recent_entries_edge():",
                "    assert recent_entries(['a', 'b'], 0) == []",
            ]
        )

    visible_tests = {"tests/test_visible.py": "\n".join(vis_lines) + "\n"}
    held_out_tests = {"tests/test_held_out.py": "\n".join(held_lines) + "\n"}
    expected_tests = sum(
        src.count("\ndef test_") + (1 if src.startswith("def test_") else 0)
        for src in (*visible_tests.values(), *held_out_tests.values())
    )
    return GeneratedRepo(
        domain="ledger",
        difficulty=difficulty,
        golden_files=golden_all,
        buggy_files=buggy_files,
        visible_tests=visible_tests,
        held_out_tests=held_out_tests,
        injections=injections,
        expected_total_tests=expected_tests,
    )


DOMAIN_BUILDERS: dict[str, Callable[[random.Random, int], GeneratedRepo]] = {
    "inventory": _build_inventory_repo,
    "ratelimit": _build_ratelimit_repo,
    "textproc": _build_textproc_repo,
    "scheduler": _build_scheduler_repo,
    "ledger": _build_ledger_repo,
}
