"""Describe prepared supervision without a tokenizer, model or test execution."""

from . import sft_prompts


def describe(stages):
    """Count effective prompts and exact (task, program) reuse before training."""
    answered, rejected, tasks = set(), set(), set()
    table = {}
    for stage, records in stages:
        method = stage["method"]
        rows = sft_prompts(records, stage.get("sft_context")) if method == "sft" else records
        first = {r["id"] for r in rows if r["kind"] == "first"}
        repair = {r["id"] for r in rows if r["kind"] == "repair"}
        n_repair = sum(r["kind"] == "repair" for r in rows)
        current = first | repair
        item = {
            "method": method,
            "rows": len(rows),
            "first": len(rows) - n_repair,
            "repair": n_repair,
            "tasks": len(current),
            "new_tasks": len(current - tasks),
            "first_only_tasks": len(first - repair),
            "repair_only_tasks": len(repair - first),
            "both_tasks": len(first & repair),
            "missing_case_hashes": sum(not r.get("cases_sha256") for r in rows),
        }
        if method != "grpo":
            targets = {(r["id"], r["target"]) for r in rows}
            item["unique_targets"] = len(targets)
            item["targets_seen_earlier"] = len(targets & answered)
            answered.update(targets)
        if method == "dpo":
            fields = (
                ("rejected", "rejected_alt") if stage.get("paired_negatives") else ("rejected",)
            )
            rejected.update((r["id"], r[k]) for r in rows for k in fields)
            item["rejected_copies"] = sum(
                r["kind"] == "repair" and any(r["code"] == r[k] for k in fields) for r in rows
            )
            if stage.get("paired_negatives"):
                item["paired_negatives"] = stage["paired_negatives"]
                item["comparisons"] = len(rows) * 2
            item["extra_problem_prompts"] = n_repair if stage.get("rpo_anchor") == "problem" else 0
        if "rpo_replay" in stage:
            labels = [r["_rpo_replay"] for r in rows]
            replay_tasks = {r["id"] for r in labels}
            more = {(r["id"], r["target"]) for r in labels}
            item["replay"] = {
                "rows": len(labels),
                "tasks": len(replay_tasks),
                "new_tasks": len(replay_tasks - tasks - current),
                "tasks_outside_pairs": len(replay_tasks - current),
                "first": sum(r["kind"] == "first" for r in labels),
                "repair": sum(r["kind"] == "repair" for r in labels),
                "unique_targets": len(more),
                "targets_outside_pairs": len(more - targets),
                "missing_case_hashes": sum(not r.get("cases_sha256") for r in labels),
            }
            answered.update(more)
            tasks.update(replay_tasks)
        tasks.update(current)
        table[stage["name"]] = item
    return {
        "stages": table,
        "tasks": len(tasks),
        "unique_targets": len(answered),
        "unique_rejections": len(rejected),
        "targets_also_rejected": len(answered & rejected),
    }
