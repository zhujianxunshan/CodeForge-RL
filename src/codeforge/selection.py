"""Development-only checkpoint decisions with explicit regression limits."""


def choose(candidates, policy):
    """Recommend an adapter only when the measured gain beats the baseline."""
    metric = policy["metric"]
    decisions = {}
    eligible = []
    for name, result in candidates.items():
        if set(result["splits"]) != {"dev"}:
            raise ValueError("Selection is restricted to dev results")
        comparison = result["splits"]["dev"]["comparison"]
        if (
            comparison["comparability"]["status"] != "matched"
            or comparison["comparability"]["notes"]
        ):
            raise ValueError(
                "Selection requires matched protocols and matching retry strategies with one checkpoint per run"
            )
        delta = comparison["delta_pp"]
        reasons = []
        if delta[metric] <= 1e-10 or delta[metric] + 1e-10 < policy["min_gain_pp"]:
            reasons.append("insufficient_gain")
        if -delta["first_rate"] > policy["max_first_drop_pp"] + 1e-10:
            reasons.append("first_answer_drop")
        if delta["first_timeout_rate"] > policy["max_timeout_increase_pp"] + 1e-10:
            reasons.append("timeout_increase")
        decisions[name] = {"eligible": not reasons, "reasons": reasons, "gain_pp": delta[metric]}
        if not reasons:
            eligible.append(
                (-delta[metric], -delta["first_rate"], delta["first_timeout_rate"], name)
            )
    return {
        "split": "dev",
        "policy": policy,
        "decisions": decisions,
        "selected": min(eligible)[-1] if eligible else "baseline",
    }
