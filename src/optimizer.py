"""Phase 3B: Prescriptive Cost Optimization & Monte Carlo SLA Simulator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize

from src.config import APP_DATA_DIR, REPORTS_DIR, ensure_directories


def evaluate_intervention_policy(
    probs: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    intervention_cost: float = 8.0,
    late_penalty: float = 95.0,
    mitigation_effectiveness: float = 0.75,
) -> dict[str, float]:
    """Evaluate expected & realized operational cost at a given probability threshold.

    Parameters
    ----------
    probs : predicted late-delivery probability P(late).
    y_true : realized binary late outcome (1 = late, 0 = on-time).
    threshold : intervene with expedited shipping when P(late) >= threshold.
    intervention_cost : BRL cost of proactive expedited shipping / seller alert.
    late_penalty : BRL expected churn + refund + support penalty when an order arrives late.
    mitigation_effectiveness : fraction of late deliveries prevented by intervention.
    """
    intervene = probs >= threshold
    n_orders = len(y_true)
    n_intervened = int(np.sum(intervene))

    # Baseline cost (no proactive intervention)
    baseline_cost = float(np.sum(y_true) * late_penalty)

    # Realized cost with policy:
    # Intervened orders incur intervention_cost; those that were going to be late have risk reduced by mitigation_effectiveness
    realized_late_unintervened = float(np.sum(y_true[~intervene]))
    realized_late_intervened = float(np.sum(y_true[intervene]) * (1.0 - mitigation_effectiveness))
    policy_cost = float(
        n_intervened * intervention_cost + (realized_late_unintervened + realized_late_intervened) * late_penalty
    )
    savings = baseline_cost - policy_cost
    savings_pct = 100.0 * savings / baseline_cost if baseline_cost > 0 else 0.0

    # Expected cost using model probabilities (ex-ante decision rule)
    expected_baseline = float(np.sum(probs) * late_penalty)
    expected_policy = float(
        n_intervened * intervention_cost
        + np.sum(probs[~intervene]) * late_penalty
        + np.sum(probs[intervene]) * (1.0 - mitigation_effectiveness) * late_penalty
    )

    return {
        "threshold": round(float(threshold), 4),
        "total_orders": int(n_orders),
        "intervened_orders": n_intervened,
        "intervention_rate_pct": round(100.0 * n_intervened / max(n_orders, 1), 2),
        "baseline_cost_brl": round(baseline_cost, 2),
        "optimized_cost_brl": round(policy_cost, 2),
        "net_savings_brl": round(savings, 2),
        "net_savings_pct": round(savings_pct, 2),
        "expected_savings_brl": round(expected_baseline - expected_policy, 2),
        "late_orders_prevented": round(float(np.sum(y_true[intervene]) * mitigation_effectiveness), 1),
    }


def optimize_sla_buffer_days(
    delay_days: np.ndarray,
    overpromise_cost_per_day: float = 1.25,
    late_penalty_base: float = 65.0,
    late_penalty_per_day: float = 4.0,
) -> dict[str, float]:
    """Find optimal promised-SLA buffer days balancing conversion friction vs late penalties."""

    def total_sla_cost(buffer_days: float) -> float:
        # Adjusted delay = actual_delay - buffer_days
        adj_delay = delay_days - buffer_days
        late_mask = adj_delay > 0
        penalty_cost = np.sum(late_mask * (late_penalty_base + late_penalty_per_day * np.maximum(adj_delay, 0.0)))
        # Adding buffer days increases promised lead time -> slight conversion / holding penalty
        buffer_friction = len(delay_days) * max(0.0, buffer_days) * overpromise_cost_per_day
        return float(penalty_cost + buffer_friction)

    res = optimize.minimize_scalar(total_sla_cost, bounds=(-2.0, 14.0), method="bounded")
    opt_buffer = float(res.x)
    base_cost = total_sla_cost(0.0)
    opt_cost = float(res.fun)
    base_late_pct = float(100.0 * np.mean(delay_days > 0))
    opt_late_pct = float(100.0 * np.mean((delay_days - opt_buffer) > 0))

    return {
        "optimal_sla_buffer_days": round(opt_buffer, 2),
        "baseline_sla_cost_brl": round(base_cost, 2),
        "optimized_sla_cost_brl": round(opt_cost, 2),
        "sla_cost_reduction_brl": round(base_cost - opt_cost, 2),
        "baseline_late_rate_pct": round(base_late_pct, 2),
        "projected_late_rate_pct": round(opt_late_pct, 2),
    }


def run_monte_carlo_simulation(
    probs: np.ndarray,
    y_true: np.ndarray,
    opt_threshold: float,
    intervention_cost: float = 8.0,
    late_penalty: float = 95.0,
    mitigation_effectiveness: float = 0.75,
    n_simulations: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Run Monte Carlo simulation over uncertainty in realization & unit costs."""
    rng = np.random.default_rng(seed)
    intervene = probs >= opt_threshold
    n_int = float(np.sum(intervene))

    sim_savings = np.empty(n_simulations, dtype=np.float64)
    sim_baseline = np.empty(n_simulations, dtype=np.float64)

    n_unint = max(1, int(np.sum(~intervene)))
    n_int_cnt = max(1, int(n_int))
    p_unint_real = float(np.mean(y_true[~intervene])) if np.any(~intervene) else 0.0
    p_int_real = float(np.mean(y_true[intervene])) if np.any(intervene) else 0.0

    for i in range(n_simulations):
        c_int = max(3.0, rng.normal(intervention_cost, intervention_cost * 0.10))
        c_pen = max(20.0, rng.normal(late_penalty, late_penalty * 0.12))
        eff = float(np.clip(rng.normal(mitigation_effectiveness, 0.06), 0.45, 0.95))

        late_unint = float(rng.binomial(n_unint, np.clip(p_unint_real, 0.0, 1.0)))
        late_int = float(rng.binomial(n_int_cnt, np.clip(p_int_real, 0.0, 1.0))) if n_int > 0 else 0.0

        base_c = (late_unint + late_int) * c_pen
        pol_c = n_int * c_int + (late_unint + late_int * (1.0 - eff)) * c_pen
        sim_baseline[i] = base_c
        sim_savings[i] = base_c - pol_c

    return {
        "n_simulations": int(n_simulations),
        "mean_baseline_cost_brl": round(float(np.mean(sim_baseline)), 2),
        "mean_net_savings_brl": round(float(np.mean(sim_savings)), 2),
        "p05_net_savings_brl": round(float(np.percentile(sim_savings, 5)), 2),
        "p50_net_savings_brl": round(float(np.percentile(sim_savings, 50)), 2),
        "p95_net_savings_brl": round(float(np.percentile(sim_savings, 95)), 2),
        "prob_positive_roi": round(float(np.mean(sim_savings > 0)), 4),
    }


def run_optimization(
    pred_path: Path = APP_DATA_DIR / "ml_test_predictions.parquet",
    orders_path: Path = APP_DATA_DIR / "orders_summary.parquet",
    intervention_cost: float = 8.0,
    late_penalty: float = 95.0,
    mitigation_effectiveness: float = 0.75,
) -> dict[str, Any]:
    """Optimize intervention threshold & SLA buffer and run Monte Carlo validation."""
    ensure_directories()
    pred_df = pd.read_parquet(pred_path)
    orders_df = pd.read_parquet(orders_path)

    probs = pred_df["pred_late_prob"].to_numpy(dtype=np.float64)
    y_true = pred_df["is_late_delivery"].to_numpy(dtype=np.float64)

    # Optimize intervention threshold via grid + scipy.optimize local refinement
    grid = np.linspace(0.05, 0.85, 81)
    curve = [
        evaluate_intervention_policy(
            probs,
            y_true,
            threshold=float(thr),
            intervention_cost=intervention_cost,
            late_penalty=late_penalty,
            mitigation_effectiveness=mitigation_effectiveness,
        )
        for thr in grid
    ]
    best_grid_row = max(curve, key=lambda r: r["net_savings_brl"])
    g_thr = float(best_grid_row["threshold"])

    # Scipy bounded refinement around best threshold region
    def neg_realized_savings(thr: float) -> float:
        res = evaluate_intervention_policy(
            probs,
            y_true,
            threshold=float(thr),
            intervention_cost=intervention_cost,
            late_penalty=late_penalty,
            mitigation_effectiveness=mitigation_effectiveness,
        )
        return -res["net_savings_brl"]

    opt_res = optimize.minimize_scalar(
        neg_realized_savings,
        bounds=(max(0.05, g_thr - 0.05), min(0.85, g_thr + 0.05)),
        method="bounded",
    )
    scipy_eval = evaluate_intervention_policy(
        probs,
        y_true,
        threshold=float(opt_res.x),
        intervention_cost=intervention_cost,
        late_penalty=late_penalty,
        mitigation_effectiveness=mitigation_effectiveness,
    )

    chosen = scipy_eval if scipy_eval["net_savings_brl"] >= best_grid_row["net_savings_brl"] else best_grid_row
    chosen_thr = float(chosen["threshold"])

    # SLA buffer optimization across all delivered orders
    delivered_delays = orders_df.loc[orders_df["delivery_delay_days"].notna(), "delivery_delay_days"].to_numpy(dtype=np.float64)
    sla_opt = optimize_sla_buffer_days(delivered_delays, late_penalty_base=late_penalty)

    # Monte Carlo risk simulation
    mc_summary = run_monte_carlo_simulation(
        probs,
        y_true,
        opt_threshold=chosen_thr,
        intervention_cost=intervention_cost,
        late_penalty=late_penalty,
        mitigation_effectiveness=mitigation_effectiveness,
    )

    # Annualize savings from chronological test window
    min_dt = pd.to_datetime(pred_df["order_purchase_ts"]).min()
    max_dt = pd.to_datetime(pred_df["order_purchase_ts"]).max()
    window_days = max(1.0, float((max_dt - min_dt).total_seconds() / 86400.0))
    annual_factor = 365.0 / window_days

    summary = {
        "parameters": {
            "intervention_cost_brl": intervention_cost,
            "late_penalty_brl": late_penalty,
            "mitigation_effectiveness": mitigation_effectiveness,
            "test_window_days": round(window_days, 1),
        },
        "optimal_policy": {
            **chosen,
            "theoretical_bayes_threshold": round(intervention_cost / (late_penalty * mitigation_effectiveness), 4),
            "annualized_net_savings_brl": round(chosen["net_savings_brl"] * annual_factor, 2),
        },
        "sla_buffer_optimization": sla_opt,
        "monte_carlo_validation": mc_summary,
        "threshold_sensitivity_curve": curve[::2],
    }

    with open(REPORTS_DIR / "optimization_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary


def main() -> None:
    summary = run_optimization()
    op = summary["optimal_policy"]
    mc = summary["monte_carlo_validation"]
    sla = summary["sla_buffer_optimization"]
    print(
        f"[opt] Optimal Threshold={op['threshold']:.2f} | Test Net Savings=R$ {op['net_savings_brl']:,.2f} "
        f"({op['net_savings_pct']:.2f}%) | Annualized=R$ {op['annualized_net_savings_brl']:,.2f}"
    )
    print(
        f"[opt] Monte Carlo 90% CI Savings: [R$ {mc['p05_net_savings_brl']:,.2f}, R$ {mc['p95_net_savings_brl']:,.2f}] "
        f"| P(ROI>0)={mc['prob_positive_roi']:.2%}"
    )
    print(f"[opt] Optimal SLA Buffer: {sla['optimal_sla_buffer_days']:.2f} days (Late rate {sla['baseline_late_rate_pct']}% -> {sla['projected_late_rate_pct']}%)")


if __name__ == "__main__":
    main()
