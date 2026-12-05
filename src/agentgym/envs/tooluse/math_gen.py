"""Procedural math and data-analysis task generator (Family B) for ToolUseEnv."""

from __future__ import annotations

import csv
import io
import json
import random
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class GeneratedMathTask:
    """Complete procedurally generated math/data-analysis problem."""

    domain: str
    difficulty: int
    prompt: str
    data_files: dict[str, str] = field(default_factory=dict)
    expected_answer: Any = None
    atol: float = 1e-4
    rtol: float = 1e-4


def _build_d1_pricing(rng: random.Random) -> GeneratedMathTask:
    qty = rng.randint(14, 48)
    unit_cost = round(rng.uniform(18.0, 95.0), 2)
    markup_pct = rng.choice([15, 20, 25, 30, 35])
    discount_pct = rng.choice([5, 10, 12, 15])
    tax_pct = rng.choice([6, 7, 8, 9, 10])
    shipping = rng.choice([25, 40, 55])

    marked = unit_cost * (1.0 + markup_pct / 100.0)
    discounted = marked * (1.0 - discount_pct / 100.0)
    subtotal = qty * discounted
    taxed = subtotal * (1.0 + tax_pct / 100.0)
    final_total = round(taxed + shipping, 2)

    prompt = (
        f"Compute the final invoice total (rounded to 2 decimal places) for an order of {qty} units:\n"
        f"- Base unit cost: ${unit_cost:.2f}\n"
        f"- Apply a {markup_pct}% markup to get the list unit price (do not round intermediate values)\n"
        f"- Apply a {discount_pct}% bulk discount on the list unit price\n"
        f"- Multiply by {qty} units, add {tax_pct}% sales tax on the subtotal, then add ${shipping:.2f} flat shipping.\n"
        "Submit a single number (float) via `submit_answer`."
    )
    return GeneratedMathTask(
        domain="pricing_arithmetic",
        difficulty=1,
        prompt=prompt,
        expected_answer=final_total,
        atol=0.0051,
        rtol=1e-7,
    )


def _build_d2_compound_recurrence(rng: random.Random) -> GeneratedMathTask:
    principal = float(rng.randint(2500, 12000))
    monthly_rate_bps = rng.randint(35, 95)  # 0.35% .. 0.95% monthly
    deposit = float(rng.randint(150, 600))
    fee = float(rng.randint(5, 25))
    months = rng.randint(12, 36)

    bal = principal
    rate = monthly_rate_bps / 10000.0
    for _ in range(months):
        bal = bal * (1.0 + rate) + deposit - fee
    answer = round(bal, 2)

    prompt = (
        f"An account starts with ${principal:.2f}. For each of {months} consecutive months:\n"
        f"1. Multiply the current balance by (1 + {monthly_rate_bps}/10000) for monthly interest.\n"
        f"2. Add a monthly deposit of ${deposit:.2f}.\n"
        f"3. Subtract a monthly maintenance fee of ${fee:.2f}.\n"
        "Do not round intermediate months. Submit the ending balance rounded to 2 decimal places "
        "as a float via `submit_answer`."
    )
    return GeneratedMathTask(
        domain="compound_recurrence",
        difficulty=2,
        prompt=prompt,
        expected_answer=answer,
        atol=0.0051,
        rtol=1e-7,
    )


def _build_d3_json_aggregation(rng: random.Random) -> GeneratedMathTask:
    departments = ["alpha", "beta", "gamma", "delta"]
    regions = ["us-east", "us-west", "eu-central"]
    n_rows = rng.randint(30, 50)
    records: list[dict[str, Any]] = []
    for idx in range(1, n_rows + 1):
        records.append(
            {
                "id": idx,
                "department": rng.choice(departments),
                "region": rng.choice(regions),
                "hours": round(rng.uniform(4.0, 40.0), 2),
                "hourly_rate": round(rng.uniform(35.0, 140.0), 2),
                "billable": rng.random() > 0.25,
            }
        )

    target_dept = rng.choice(departments)
    target_region = rng.choice(regions)
    matching = [
        r
        for r in records
        if r["department"] == target_dept and r["region"] == target_region and r["billable"]
    ]
    if not matching:
        # Ensure at least 2 matching records deterministically
        records[0]["department"] = target_dept
        records[0]["region"] = target_region
        records[0]["billable"] = True
        records[1]["department"] = target_dept
        records[1]["region"] = target_region
        records[1]["billable"] = True
        matching = [
            r
            for r in records
            if r["department"] == target_dept and r["region"] == target_region and r["billable"]
        ]

    total_hours = sum(float(r["hours"]) for r in matching)
    total_rev = sum(float(r["hours"]) * float(r["hourly_rate"]) for r in matching)
    weighted_avg_rate = round(total_rev / total_hours, 4)

    prompt = (
        "Inspect the read-only file `dataset.json` in your working directory using `run_python`.\n"
        f"Filter for records where `department == '{target_dept}'`, `region == '{target_region}'`, "
        "and `billable is True`.\n"
        "Compute the hours-weighted average `hourly_rate` = sum(hours * hourly_rate) / sum(hours), "
        "rounded to 4 decimal places.\n"
        "Submit the resulting float via `submit_answer`."
    )
    return GeneratedMathTask(
        domain="json_weighted_avg",
        difficulty=3,
        prompt=prompt,
        data_files={"dataset.json": json.dumps(records, indent=2)},
        expected_answer=weighted_avg_rate,
        atol=5e-5,
        rtol=1e-7,
    )


def _build_d4_csv_tiered_analysis(rng: random.Random) -> GeneratedMathTask:
    teams = ["core", "growth", "platform", "ml", "infra"]
    n_rows = rng.randint(55, 80)
    t1 = float(rng.randint(800, 1500))
    t2 = t1 + float(rng.randint(1000, 2000))
    r1 = round(rng.uniform(0.04, 0.07), 2)
    r2 = round(r1 + 0.04, 2)
    r3 = round(r2 + 0.05, 2)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["tx_id", "team", "amount", "refunded"])
    team_totals: dict[str, float] = {t: 0.0 for t in teams}

    for tx_id in range(1, n_rows + 1):
        team = rng.choice(teams)
        amount = round(rng.uniform(90.0, 650.0), 2)
        refunded = "true" if rng.random() < 0.15 else "false"
        writer.writerow([tx_id, team, f"{amount:.2f}", refunded])
        if refunded == "false":
            team_totals[team] += amount

    def _tiered_fee(vol: float) -> float:
        if vol <= t1:
            return vol * r1
        if vol <= t2:
            return t1 * r1 + (vol - t1) * r2
        return t1 * r1 + (t2 - t1) * r2 + (vol - t2) * r3

    best_team = max(teams, key=lambda t: (_tiered_fee(team_totals[t]), t))
    total_fee = round(sum(_tiered_fee(v) for v in team_totals.values()), 2)

    expected = {"top_team": best_team, "total_fee": total_fee}
    prompt = (
        "Inspect the read-only CSV file `transactions.csv` (`tx_id,team,amount,refunded`) using `run_python`.\n"
        "1. Exclude rows where `refunded == 'true'`.\n"
        "2. Sum net `amount` per `team`.\n"
        "3. Apply a progressive fee to each team's net volume:\n"
        f"   - First ${t1:.2f} at rate {r1:.2f}\n"
        f"   - Next ${t2 - t1:.2f} (up to ${t2:.2f}) at rate {r2:.2f}\n"
        f"   - Anything above ${t2:.2f} at rate {r3:.2f}\n"
        'Submit a JSON object `{"top_team": <team with highest fee>, "total_fee": <sum of all teams\' fees rounded to 2 decimals>}`.'
    )
    return GeneratedMathTask(
        domain="csv_tiered_fees",
        difficulty=4,
        prompt=prompt,
        data_files={"transactions.csv": buf.getvalue()},
        expected_answer=expected,
        atol=0.0051,
        rtol=1e-7,
    )


def _build_d5_knapsack_optimization(rng: random.Random) -> GeneratedMathTask:
    n_items = rng.randint(15, 18)
    capacity = rng.randint(35, 55)
    items: list[dict[str, Any]] = []
    for idx in range(1, n_items + 1):
        items.append(
            {
                "item_id": f"I{idx:02d}",
                "weight": rng.randint(3, 14),
                "value": rng.randint(10, 95),
                "critical": rng.random() < 0.35,
            }
        )
    # Require at least min_critical critical items AND total weight <= capacity
    critical_weights: list[int] = sorted(int(it["weight"]) for it in items if it["critical"])
    if len(critical_weights) < 2:
        items[0]["critical"] = True
        items[1]["critical"] = True
        critical_weights = sorted(int(it["weight"]) for it in items if it["critical"])
    min_critical = 2
    # Guarantee feasibility
    if sum(critical_weights[:min_critical]) > capacity:
        capacity = sum(critical_weights[:min_critical]) + 10

    # Exact DP: state (w, c_count) -> max_value
    dp: dict[tuple[int, int], int] = {(0, 0): 0}
    for it in items:
        w = int(it["weight"])
        v = int(it["value"])
        c = 1 if it["critical"] else 0
        next_dp = dict(dp)
        for (cur_w, cur_c), cur_v in dp.items():
            nw = cur_w + w
            if nw <= capacity:
                nc = min(min_critical, cur_c + c)
                cand = cur_v + v
                if cand > next_dp.get((nw, nc), -1):
                    next_dp[(nw, nc)] = cand
        dp = next_dp

    best_value = max(val for (w, c), val in dp.items() if w <= capacity and c >= min_critical)
    prompt = (
        "Inspect the read-only file `items.json` using `run_python`.\n"
        f"Select a subset of items maximizing total `value` subject to:\n"
        f"- Total `weight` <= {capacity}\n"
        f"- At least {min_critical} selected items have `critical == True`\n"
        "Each item can be chosen at most once (0/1 constrained knapsack).\n"
        "Submit the exact maximum achievable integer `value` via `submit_answer`."
    )
    return GeneratedMathTask(
        domain="constrained_knapsack",
        difficulty=5,
        prompt=prompt,
        data_files={"items.json": json.dumps(items, indent=2)},
        expected_answer=int(best_value),
        atol=0.0,
        rtol=0.0,
    )


def generate_math_task(rng: random.Random, difficulty: int) -> GeneratedMathTask:
    """Generate a deterministic multi-step math/data-analysis task."""
    builders = {
        1: _build_d1_pricing,
        2: _build_d2_compound_recurrence,
        3: _build_d3_json_aggregation,
        4: _build_d4_csv_tiered_analysis,
        5: _build_d5_knapsack_optimization,
    }
    return builders[difficulty](rng)
