"""Authoritative backend-state verifier for WebEnv."""

from __future__ import annotations

from typing import Any

from agentgym.core.types import RewardConfig, Task, VerificationResult
from agentgym.core.verifier import compute_reward


class WebVerifier:
    """Verifies WebEnv episodes strictly from backend DB/store state (never DOM)."""

    async def verify(
        self,
        task: Task,
        env_state: Any,
        reward_config: RewardConfig,
    ) -> VerificationResult:
        if not isinstance(env_state, dict):
            raise ValueError("WebVerifier expects dict env_state.")

        record = env_state.get("submitted_record")
        if not isinstance(record, dict):
            return VerificationResult(
                passed=False,
                score=0.0,
                reward=compute_reward(passed=False, score=0.0, reward_config=reward_config),
                failure_reason="No completed backend record found on submission.",
            )

        site_type = task.ground_truth["site_type"]
        if record.get("site_type") != site_type:
            return VerificationResult(
                passed=False,
                score=0.0,
                reward=compute_reward(passed=False, score=0.0, reward_config=reward_config),
                failure_reason=f"Expected site_type={site_type!r}, got {record.get('site_type')!r}.",
            )

        if site_type == "travel":
            checks = self._check_travel(task.ground_truth, record)
        elif site_type == "store":
            checks = self._check_store(task.ground_truth, record)
        elif site_type == "portal":
            checks = self._check_portal(task.ground_truth, record)
        else:
            raise ValueError(f"Unsupported site_type: {site_type!r}")

        passed_checks = sum(1 for ok in checks.values() if ok)
        total_checks = max(len(checks), 1)
        score = passed_checks / total_checks
        passed = passed_checks == len(checks)
        failed_keys = [k for k, ok in checks.items() if not ok]

        return VerificationResult(
            passed=passed,
            score=score,
            reward=compute_reward(passed=passed, score=score, reward_config=reward_config),
            failure_reason=None
            if passed
            else f"Mismatched backend fields: {', '.join(failed_keys)}",
            details={"checks": checks, "submitted_record": record},
        )

    @staticmethod
    def _check_travel(gt: dict[str, Any], rec: dict[str, Any]) -> dict[str, bool]:
        return {
            "flight_id": rec.get("flight_id") in gt["valid_flight_ids"],
            "origin": rec.get("origin") == gt["origin"],
            "destination": rec.get("destination") == gt["destination"],
            "date": rec.get("date") == gt["date"],
            "passenger_name": str(rec.get("passenger_name", "")).strip().lower()
            == str(gt["passenger_name"]).strip().lower(),
            "checked_bag": bool(rec.get("checked_bag")) == bool(gt["checked_bag"]),
            "seat_class": rec.get("seat_class") == gt["seat_class"],
            "total_price": rec.get("total_price") == gt["expected_total_price"],
        }

    @staticmethod
    def _check_store(gt: dict[str, Any], rec: dict[str, Any]) -> dict[str, bool]:
        items = rec.get("items", [])
        matching_qty = sum(
            int(it.get("qty", 0))
            for it in items
            if it.get("product_id") == gt["product_id"] and it.get("variant") == gt["variant"]
        )
        total_cart_qty = sum(int(it.get("qty", 0)) for it in items)
        return {
            "item_and_variant": matching_qty == int(gt["qty"]) and total_cart_qty == int(gt["qty"]),
            "promo_code": str(rec.get("promo_code", "")).upper() == str(gt["promo_code"]).upper(),
            "shipping_name": str(rec.get("shipping_name", "")).strip().lower()
            == str(gt["shipping_name"]).strip().lower(),
            "shipping_address": str(rec.get("shipping_address", "")).strip().lower()
            == str(gt["shipping_address"]).strip().lower(),
            "total": abs(float(rec.get("total", -1.0)) - float(gt["expected_total"])) < 0.02,
        }

    @staticmethod
    def _check_portal(gt: dict[str, Any], rec: dict[str, Any]) -> dict[str, bool]:
        return {
            "applicant_name": str(rec.get("applicant_name", "")).strip().lower()
            == str(gt["applicant_name"]).strip().lower(),
            "email": str(rec.get("email", "")).strip().lower() == str(gt["email"]).strip().lower(),
            "department": rec.get("department") == gt["department"],
            "request_type": rec.get("request_type") == gt["request_type"],
            "project_title": str(rec.get("project_title", "")).strip()
            == str(gt["project_title"]).strip(),
            "budget_usd": int(rec.get("budget_usd", -1)) == int(gt["budget_usd"]),
            "priority": rec.get("priority") == gt["priority"],
            "agreed_terms": bool(rec.get("agreed_terms")) is True,
        }
