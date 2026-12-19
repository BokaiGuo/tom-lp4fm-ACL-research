"""Estimate support and risk-difference gate sensitivity without outcome data."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binom
from scipy.optimize import brentq


def support_probability(stories, hidden_prevalence, mapping_rate):
    """Joint probability of reaching mapped coverage and hidden-count minima."""
    mapped = np.arange(math.ceil(stories * .90), stories + 1)
    return float(np.sum(
        binom.pmf(mapped, stories, mapping_rate) * binom.sf(19, mapped, hidden_prevalence)
    ))


def simulate(stories, hidden, difference, trials, resamples, rng):
    mapping = .95
    pairwise_correct = .75
    baseline_error = .15
    hidden_risk = baseline_error + difference
    mapped_hidden = mapping * hidden
    mapped_other_pairwise = mapping * (pairwise_correct - hidden)
    probabilities = [
        mapped_hidden * hidden_risk, mapped_hidden * (1 - hidden_risk),
        mapped_other_pairwise * baseline_error, mapped_other_pairwise * (1 - baseline_error),
        mapping * (1 - pairwise_correct), 1 - mapping,
    ]
    cohorts = rng.multinomial(stories, probabilities, size=trials)
    support = cohorts[:, :2].sum(axis=1) >= 20
    coverage = cohorts[:, -1] <= stories - math.ceil(.90 * stories)
    interval_pass = 0
    for counts in cohorts[support & coverage]:
        draws = rng.multinomial(stories, counts / stories, size=resamples)
        hidden_denominator = draws[:, :2].sum(axis=1)
        other_denominator = draws[:, 2:4].sum(axis=1)
        valid = (hidden_denominator > 0) & (other_denominator > 0)
        if valid.any():
            deltas = (draws[valid, 0] / hidden_denominator[valid]
                      - draws[valid, 2] / other_denominator[valid])
            interval_pass += bool(np.quantile(deltas, .025) > .05)
    rate = interval_pass / trials
    return {
        "stories": stories,
        "hidden_prevalence": hidden,
        "true_risk_difference": difference,
        "support_and_coverage_probability_exact": support_probability(stories, hidden, mapping),
        "all_three_gates_probability_mc": rate,
        "trials_passing_all_three": interval_pass,
        "monte_carlo_standard_error": math.sqrt(rate * (1 - rate) / trials),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=1600)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    if args.trials < 1 or args.resamples < 1:
        parser.error("Simulation and bootstrap draw counts must be positive")
    registry = json.loads(args.registry.read_text())
    if registry["decision"] != "cross_dataset_option_free_registry_frozen_pre_generation":
        raise ValueError("An official frozen registry decision is required")
    maximum = registry["n_registry_clusters"]["OpenToM"]
    sample_sizes = (150, maximum)
    prevalences = (.03, .06, .10, .20)
    rng = np.random.default_rng(20261219)
    support = [
        dict(stories=n, hidden_prevalence=p, mapping_rate=q,
             probability=support_probability(n, p, q))
        for n in sample_sizes for p in prevalences for q in (.90, .95, .99)
    ]
    support_targets = [
        dict(stories=n, mapping_rate=.95, probability=target,
             minimum_hidden_prevalence=brentq(
                 lambda prevalence: support_probability(n, prevalence, .95) - target, 0, 1,
             ))
        for n in sample_sizes for target in (.80, .90)
    ]
    simulations = [
        simulate(n, p, delta, args.trials, args.resamples, rng)
        for n in sample_sizes for p in prevalences for delta in (.10, .20, .30)
    ]
    result = {
        "claim_eligible": False,
        "design_only": True,
        "registry_decision": str(args.registry),
        "sample_sizes": sample_sizes,
        "sampling_model": "independent stories; one item per story; mapping independent of H and error",
        "simulation_assumptions": {
            "seed": 20261219, "mapping_rate": .95, "pairwise_correct_rate": .75,
            "error_rate_among_pairwise_correct_without_hidden_failure": .15,
            "trials": args.trials, "simulation_bootstrap_resamples": args.resamples,
        },
        "support_and_coverage": support,
        "hidden_prevalence_for_support_targets": support_targets,
        "support_coverage_and_risk_difference": simulations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
