"""Deterministic metric, limit, and test-feasibility calculations."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any


def evaluate_secondary_limit(
    value: float | None,
    operator: str,
    limit: float,
) -> bool | None:
    """Evaluate secondary metric compliance; returns None if value is missing/pending."""
    if value is None:
        return None
    if operator == "<=":
        return value <= limit + 1e-9
    if operator == ">=":
        return value >= limit - 1e-9
    raise ValueError(f"Unsupported secondary operator: {operator!r}")


def calc_metrics(
    objective: str,
    spend_usd: float,
    outcomes: int | None,
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
) -> dict[str, Any]:
    """Compute primary metric value and unit deterministically."""
    if outcomes is None:
        unit = "USD" if objective in ("cost_per_outcome", "net_value") else "outcomes"
        return {"name": objective, "value": None, "unit": unit, "status": "pending"}

    if objective == "cost_per_outcome":
        if outcomes <= 0:
            return {"name": objective, "value": None, "unit": "USD", "status": "unavailable"}
        return {
            "name": objective,
            "value": round(spend_usd / outcomes, 2),
            "unit": "USD",
            "status": "confirmed",
        }
    if objective == "max_confirmed_outcomes":
        return {
            "name": objective,
            "value": int(outcomes),
            "unit": "outcomes",
            "status": "confirmed",
        }
    if objective == "net_value":
        unit_val = (outcome_value_usd or 0.0) - (incentive_cost_usd or 0.0)
        net = round(outcomes * unit_val - spend_usd, 2)
        return {
            "name": objective,
            "value": net,
            "unit": "USD",
            "status": "confirmed",
        }
    raise ValueError(f"Unsupported objective: {objective!r}")


def calc_test_feasibility(
    request_budget_usd: float,
    allocated_usd: float,
    arm1_cost_usd: float,
    arm2_cost_usd: float,
    one_time_fee_usd: float = 0.0,
    delivery_days: int = 0,
    reporting_lag_days: int = 0,
    as_of: str | None = None,
    test_deadline: str | None = None,
) -> dict[str, Any]:
    """Compute full test cost, budget fit, and delivery + reporting lag vs deadline."""
    est_cost = round(float(arm1_cost_usd) + float(arm2_cost_usd) + float(one_time_fee_usd), 2)
    available = round(float(request_budget_usd) - float(allocated_usd), 2)
    fits_budget = est_cost <= available + 1e-9

    result: dict[str, Any] = {
        "estimated_cost_usd": est_cost,
        "available_for_test_usd": available,
        "fits_budget": fits_budget,
    }
    if as_of and test_deadline:
        total_days = int(delivery_days) + int(reporting_lag_days)
        settled_on = date.fromisoformat(as_of) + timedelta(days=total_days)
        deadline_dt = date.fromisoformat(test_deadline)
        result["total_days_required"] = total_days
        result["earliest_settled_date"] = settled_on.isoformat()
        result["test_deadline"] = test_deadline
        result["fits_deadline"] = settled_on <= deadline_dt
    return result
