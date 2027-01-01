"""Recompute the measured code-model comparisons from public counts. No GPU or third-party packages."""

import argparse
import json
import math
from pathlib import Path

import contexts
import heldout
import likelihood_summary
import paired_solves
import verify_additional
import verify_breadth
import verify_contrast
import verify_edits
import verify_engineering
import verify_functions
import verify_modern
import verify_mutations
import verify_positive
import verify_replay
import verify_retention
import verify_roles
import verify_runtime
import verify_scale
import verify_spare
import verify_specifications
import verify_stability
import verify_stops
import verify_study
import verify_targets

ROOT = Path(__file__).resolve().parent
VIEWS = {
    "p1": "rpo-dpo",
    "p2": "public-dpo",
    "p3": "anchor-mixed",
    "p4": "observed-copy",
    "positive": "dpop-dpo",
    "edits": "edits-shifted",
    "edits_rpo": "edits-rpo",
    "matched": "edits-rpo",
    "mutations_rpo": "edited-observed",
    "mutations_dpo": "edited-observed",
    "contrast_dpo": "joint-mean",
    "contrast_rpo": "joint-mean",
    "breadth_sft": "broad-narrow",
    "breadth_rpo": "broad-narrow",
    "sft": "fresh-relabel",
    "rpo": "fresh-relabel",
}
SIDES = ("baseline", "current")
MEASURES = contexts.MEASURES


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def close(a, b):
    return type(a) in (float, int) and math.isclose(a, b, abs_tol=1e-10, rel_tol=0)


def check_row(row, counts, n, errors):
    """Validate both margins and the set of feasible gain/loss tables."""
    require(row["attempts"] == n and row["fixed_errors"] == errors, "Wrong denominators")
    for key in MEASURES:
        den = errors if key.startswith("fixed") else n
        old, new = [counts[side][key] for side in SIDES]
        gain, loss = row["gained"][key], row["lost"][key]
        require(
            all(type(x) is int and x >= 0 for x in [gain, loss, old, new])
            and gain - loss == new - old
            and loss <= old
            and old + gain <= den,
            f"Infeasible gain or loss for {key}",
        )
        require(
            row["baseline"][key] == old and row["current"][key] == new,
            f"Counts differ for {key}",
        )
        require(
            close(row["delta_pp"][key], 100 * (new - old) / den),
            f"Wrong delta for {key}",
        )


def reconcile(study, evidence, contrast, data, *, plan=None, pairs=None):
    """Cross-check the generic compare-seeds export with independent contest calculations."""
    external = plan is not None
    n = 416 if external else 176
    errors = study["fixed_eligible"] if external else 149
    seeds = list(heldout.SEEDS)
    if external:
        names = [plan["families"][k] for k in ("p1", plan["main"])]
    else:
        names = [[arm + str(s) for s in seeds] for arm in contrast.split("-")[::-1]]
    runs = evidence["runs"]
    require(
        evidence["version"] == 1
        and evidence["tasks"] == n
        and evidence["split"] == ("test" if external else "dev")
        and evidence["strategy"] == "repair"
        and evidence["trials_per_task"] == 1
        and evidence["distinct_policies"] == dict.fromkeys(SIDES, len(seeds))
        and [row["training_seed"] for row in runs] == seeds,
        "Incorrect paired evaluation settings",
    )
    totals = {side: dict.fromkeys(MEASURES, 0) for side in SIDES}
    for i, row in enumerate(runs):
        counts = {}
        for side, models in zip(SIDES, names):
            m = models[i]
            if external:
                own = study["runs"][f"{m}/{m}"]
                fixed = study["runs"][f"base/{m}"]
                counts[side] = {
                    "first": own["first"],
                    "first_timeouts": own["first_timeouts"],
                    "final": own["final"],
                    "fixed": fixed["repaired"],
                    "fixed_copies": fixed["copies"],
                    "fixed_timeouts": fixed["retry_timeouts"],
                }
            else:
                counts[side] = study["runs"][m]
            for k in MEASURES:
                totals[side][k] += counts[side][k]
        check_row(row, counts, n, errors)
        if pairs is not None:
            grid = pairs["seeds"][str(seeds[i])]
            for k in ("first", "final", "fixed"):
                for direction in ("gained", "lost"):
                    require(
                        row[direction][k] == grid[k][direction],
                        f"{k} transition mismatch",
                    )
    pooled = evidence["pooled"]
    check_row(pooled, totals, len(seeds) * n, len(seeds) * errors)
    for direction in ("gained", "lost"):
        for key in MEASURES:
            require(
                sum(row[direction][key] for row in runs) == pooled[direction][key],
                "Pooled transitions differ from seed totals",
            )
    expected = study["contrasts"][contrast]
    boot = evidence["bootstrap"]
    base = next(i for i, k in enumerate(data["cells"]) if k.startswith("base/"))
    with_errors = sum(block[base][2] > 0 for block in data["contests"])
    require(
        boot["groups_with_fixed_errors"] == with_errors
        and boot["groups"] == study["contests"]
        and boot["unit"] == "group"
        and boot["draws"] == study["draws"] == 10000
        and boot["seed"] == study["seed"] == 17
        and boot["usable_draws"] == expected["usable_draws"],
        "Unexpected bootstrap settings",
    )
    for key in MEASURES:
        interval = boot["ci95_pp"][key]
        require(
            len(interval) == 2
            and all(close(x, y) for x, y in zip(interval, expected["ci95_pp"][key])),
            f"Resampled interval differs for {key}",
        )
    return pooled


def development(root, group):
    if group in heldout.STUDIES:
        folder, arms = heldout.STUDIES[group]
    elif group in ("mutations_dpo", "mutations_rpo"):
        folder = "mutations/" + group.split("_", 1)[1]
        arms = verify_mutations.ARMS
    elif group in ("contrast_dpo", "contrast_rpo"):
        folder = "contrast/" + group.split("_", 1)[1]
        arms = verify_contrast.ARMS
    elif group in ("breadth_sft", "breadth_rpo"):
        folder = "breadth/" + group.split("_", 1)[1]
        arms = ("repair", *verify_breadth.SFT) if group == "breadth_sft" else verify_breadth.RPO
    elif group in ("edits", "edits_rpo", "matched"):
        folder = "edits" if group == "edits_rpo" else group
        arms = verify_edits.ORIGINAL if group == "edits" else verify_edits.MATCHED
    elif group == "positive":
        folder, arms = group, verify_positive.ARMS
    else:
        folder, arms = "targets/" + group, ("repair", "relabel", "fresh")
    base = root / "results" / folder
    joint = group == "edits_rpo"
    data = read(base / ("with-rpo.json" if joint else "matrix.json"))
    study = verify_edits.paired(root) if joint else contexts.summarize(data, arms=arms)
    require(
        study["contests"] == 144 and study["training_seeds"] == list(heldout.SEEDS),
        "Unexpected development grid",
    )
    pair = VIEWS[group]
    report = "with-rpo-paired.json" if joint else "paired-seeds.json"
    outcomes = reconcile(study, read(base / report), pair, data)
    require(
        all((run["tasks"], run["fixed_eligible"]) == (176, 149) for run in study["runs"].values()),
        "Unexpected task or fixed-error count",
    )
    if group in heldout.STUDIES:
        tables = contexts.repair_changes(study, read(base / "repair-transitions.json"), arms=arms)
        a, b = pair.split("-")
        for direction in ("gained", "lost"):
            require(
                outcomes[direction]["fixed"] == tables[b + "-to-" + a][direction],
                "Fixed repair transitions differ",
            )
    study.update(display_pair=pair, outcomes=outcomes)
    return study


def reproduce(root, archive=None, *, dev_only=False, supplemental=False):
    index = read(root / "protocols/study-snapshots.json")
    fits = verify_study.validate_index(index)
    if archive is not None:
        fits["archive_files"] = verify_study.verify_archive(index, archive)
    tests = root / "results/external"
    plan = read(tests / "checkpoints.json")
    selection = heldout.verify_development(root, plan)
    fits["selected"] = verify_study.verify_selection(index["runs"], plan)
    dev = {k: development(root, k) for k in heldout.STUDIES}
    checks = {k: verify_stability.development(root, k) for k in ("p12", "p3", "p4")}
    out = {
        "training": fits,
        "selection": selection,
        "development": dev,
        "stability": checks,
    }
    if not dev_only:
        data = read(tests / "matrix.json")
        study = heldout.summarize(data, plan)
        require(
            (study["contests"], study["tasks"]) == (285, 416),
            "Unexpected independent catalog",
        )
        pairs = paired_solves.summarize(data, plan, read(tests / "paired-solves.json"))
        outcomes = reconcile(
            study,
            read(tests / "paired-seeds.json"),
            study["primary"],
            data,
            plan=plan,
            pairs=pairs,
        )
        study.update(display_pair=study["primary"], outcomes=outcomes)
        transfer = heldout.transfer(read(root / "results/transfer/counts.json"), plan)
        require(
            [transfer[k]["tasks"] for k in ("apps", "taco")] == [22, 43],
            "Unexpected transfer catalogs",
        )
        checks.update(verify_stability.external(root, data, transfer))
        extra = verify_additional.verify(root)
        prior = extra["final"]["original"]
        main = study["contrasts"][study["primary"]]
        require(
            all(main[k]["final"] == prior[k] for k in ("delta_pp", "ci95_pp")),
            "Additional check changed the original contrast",
        )
        out.update(independent=study, transfer=transfer, additional=extra)
    if supplemental:
        names = (
            "sft",
            "rpo",
            "positive",
            "breadth_sft",
            "breadth_rpo",
            "edits",
            "matched",
            "contrast_dpo",
            "contrast_rpo",
            "mutations_dpo",
            "mutations_rpo",
        )
        for group in (*names, "roles"):
            checks[group] = verify_stability.development(root, group)
        out["engineering"] = {
            "training": verify_engineering.training(root),
            "prediction": verify_engineering.prediction(root),
        }
        out["mutations"] = verify_mutations.verify(root)
        out["positive"] = verify_positive.verify(root)
        out["likelihood"] = likelihood_summary.verify(root)
        out["retry_transfer"] = verify_roles.verify(root)
        out["supplemental_training"] = verify_targets.verify(root)
        out["breadth"] = verify_breadth.verify(root)
        out["specifications"] = verify_specifications.verify(root)
        checks["specs"] = out["specifications"]["audit"]
        out["token_training"] = {
            "global": verify_edits.training(root),
            "optimizer": verify_edits.training(root, matched=True),
            "calibration": verify_edits.calibration(root),
        }
        out["two_failures"] = {
            "training": verify_contrast.training(root),
            "comparison": verify_contrast.matched(root),
        }
        out["supplemental"] = {k: development(root, k) for k in (*names, "edits_rpo")}
        out["mutations"]["decision"] = verify_mutations.decision(
            out["supplemental"]["mutations_rpo"]["contrasts"]
        )
        splits = ("dev",) if dev_only else ("dev", "external")
        out["reference7b"] = {k: verify_scale.verify(root, "reference7b", k) for k in splits}
        for split in splits:
            checks["reference7b_" + split] = out["reference7b"][split]["checks"]
        out["modern_training"] = verify_modern.training(root)
        out["modern"] = verify_scale.verify(root, "modern", "dev")
        checks["modern"] = out["modern"]["checks"]
        out["runtime"] = verify_runtime.verify(root)
        out["stop_counts"] = verify_stops.verify(root)
        verify_stops.align(out["stop_counts"], out["modern"]["summary"])
        out["retention"] = verify_retention.verify(root, out["modern"])
        checks["retention"] = out["retention"]["checks"]
        if not dev_only:
            out["functions"] = verify_functions.verify(root)
            out["replay"] = verify_replay.verify(root)
            checks["replay"] = out["replay"]["checks"]
            out["spare"] = verify_spare.verify(root, out["replay"]["summary"])
            out["posthoc_checkpoints"] = verify_scale.checkpoint_comparisons(
                root, out["reference7b"]["external"]["summary"], out["replay"]["summary"]
            )
        for seed in heldout.SEEDS:
            key = "repair" + str(seed)
            require(
                out["supplemental"]["breadth_sft"]["runs"][key]
                == out["supplemental"]["sft"]["runs"][key],
                "Mismatch in the reused repair-only control",
            )
    return out


def display(out):
    def row(label, study):
        pair = study["display_pair"]
        x = study["outcomes"]
        metric = (
            "first"
            if label
            in ("sft", "positive", "breadth_sft", "breadth_rpo", "mutations_rpo", "mutations_dpo")
            else "final"
        )
        lo, hi = study["contrasts"][pair]["ci95_pp"][metric]
        changes = "  ".join(
            f"{x['delta_pp'][k]:+6.2f}" for k in ("first", "final", "fixed", "first_timeouts")
        )
        return f"{label:11} {pair:16} {changes}   {metric} [{lo:+.2f}, {hi:+.2f}]"

    fits = out["training"]
    choice = out["selection"]
    lines = [
        f"Main study: {fits['fits']} fits, {fits['updates']} updates, {fits['selected']} selected weight digests.",
        f"Locked family {choice['main']}, demo {choice['demo']}. Differences in percentage points.",
        "Set         New - reference   First   Final   Fixed  1st TO   95% paired contest interval",
        *(row(k, v) for k, v in out["development"].items()),
    ]
    if "independent" in out:
        study = out["independent"]
        additional = out["additional"]
        retained = additional["final"]["retained"]
        low, high = retained["ci95_pp"]
        lines.extend(
            [
                row("independent", study),
                (
                    f"Additional cases on {additional['extra_tasks']} tasks. After observed failures: "
                    f"final {retained['delta_pp']:+.2f} [{low:+.2f}, {high:+.2f}] pp. "
                    "Uncovered passes remain unverified."
                ),
                f"Primary lower bound > 0: {study['primary_positive_interval']}. Both skill criteria: {study['both_skill_point_estimates']}.",
            ]
        )
    if "supplemental" in out:
        aux = out["supplemental_training"]
        lines.append(
            f"Supplemental development study: {aux['fits']} fits, {aux['updates']} updates, separate from selection."
        )
        pos = out["positive"]
        shift = pos["likelihood"]["contrasts"]["dpop-dpo/decline_pp"]
        lines.append(
            f"Chosen-likelihood study used {pos['fits']} new fits and {pos['steps']} updates. DPOP minus DPO changed the share of training solutions with lower probability by {shift['change']:+.2f} points."
        )
        lines.extend(row(k, v) for k, v in out["supplemental"].items())
        lines.append(
            "Training-side likelihood diagnostics verified for the parent and 12 adapters."
        )
        runtime = out["runtime"]
        lines.append(
            f"4B cold-cache probes. The single seeded timing entry matched "
            f"{runtime['one_key_matches']}/3 generation digests. "
            "The community study restarted from its base on one runtime."
        )
        if "functions" in out:
            x = out["functions"]["contrasts"]["p10rjoint-p10rmean"]
            low, high = x["interval"]
            lines.append(
                "HumanEval complete-function diagnostic, 164 reused tasks. "
                f"Joint minus mean RPO {x['delta_pp']:+.2f} [{low:+.2f}, {high:+.2f}] pp."
            )
            sample = out["replay"]["summary"]
            lines.append(
                f"Separate TACO training holdout of {sample['catalog']['tasks']} tasks, "
                f"{sample['groups']} source groups. Supervised allocation on first answers."
            )
            for pair in ("coverage-rpo", "coverage-random"):
                effect = sample["contrasts"][pair]["first"]
                low, high = effect["ci95_pp"]
                lines.append(
                    f"  {pair} {effect['delta_pp']:+.2f} [{low:+.2f}, {high:+.2f}] pp. "
                    f"Gained {effect['left_only']}, lost {effect['right_only']}."
                )
            extra = out["spare"]
            lines.append(
                f"  Extra audit across {extra['tasks']} tasks and {extra['cases']} tests. "
                f"{extra['outcomes'].get('pass', 0)}/{extra['programs']} distinct covered programs "
                f"passed both suites. {extra['uncovered']} had no extra check."
            )
        coverage = out["breadth"]
        before = coverage["covered"]["narrow"]
        after = coverage["covered"]["broad"]
        challenge = out["specifications"]["contrasts"]["p7rbroad-p7rnarrow"]
        low, high = challenge["interval"]
        lines.extend(
            [
                f"Task coverage used {coverage['fits']} new fits and {coverage['updates']} updates. Unique training tasks {before} to {after}.",
                f"Paired rules after RPO, both solved. Broad minus narrow {challenge['delta_pp']:+.2f} [{low:+.2f}, {high:+.2f}] pp.",
            ]
        )
        token = out["token_training"]
        replay = token["calibration"]["active"]
        lines.append(
            f"Token controls used {token['global']['fits'] + token['optimizer']['fits']} fits. "
            f"Above-threshold positions at edit starts before training fell from "
            f"{replay['global']['edits']} to {replay['matched']['edits']} when matching batches."
        )
        mutation = out["mutations"]
        wins, losses, ties = mutation["methods"]["rpo"]["changes"]["edited-observed"]["first"]
        lines.append(
            f"Verified {mutation['changed']}/820 negative substitutions. "
            f"RPO first answers gained {wins}, lost {losses}, tied {ties} task-seed pairs."
        )
        dual = out["two_failures"]["training"]
        lines.append(
            f"Two failure types. Verified {dual['fits']} fits with {dual['steps']} optimizer updates."
        )
        for split, part in out["reference7b"].items():
            run = part["summary"]["runs"]["q7"]
            lines.append(
                f"7B {split} on {part['summary']['catalog']['tasks']} problems. First {run['first']}, final {run['final']}."
            )
        for data_name, studies in out.get("posthoc_checkpoints", {}).items():
            for pair, diff in studies["contrasts"].items():
                metrics = []
                for kind in ("first", "final", "fixed", "first_timeouts"):
                    lo, hi = diff[kind]["ci95_pp"]
                    metrics.append(f"{kind} {diff[kind]['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
                lines.append(f"Post hoc {data_name}, {pair} in pp. " + " | ".join(metrics))
        for family in verify_scale.FAMILIES:
            runs = out["modern"]["summary"]["runs"]
            counts = [runs[family + "_" + method]["final"] for method in verify_scale.OPTIONS]
            lines.append(
                f"Qwen3.5 {family} final solves in base, SFT, DPO, RPO, edits order {counts}."
            )
        keep = out["retention"]
        first = keep["summary"]["contrasts"]["prefix-uniform"]["first"]
        low, high = first["ci95_pp"]
        lines.append(
            f"4B first answers, Prefix minus Uniform. {first['delta_pp']:+.2f} pp "
            f"[{low:+.2f}, {high:+.2f}]. Dual gain vs base {keep['decision']['dual_gain']}."
        )
        engineering = out["engineering"]
        repeated = engineering["training"]["comparisons"]
        same = sum(row["identical_files"] for row in repeated.values())
        recovered = engineering["prediction"]["resumed_byte_identical"]
        lines.append(
            f"Engineering checks: {same}/{len(repeated)} weight pairs and "
            f"{sum(recovered.values())}/{len(recovered)} resumed prediction files were byte-identical."
        )
        for name, table in out["retry_transfer"].items():
            gap = table["repair_gain_gap"]
            low, high = gap["ci95"]
            lines.append(
                f"{name} vs self: solver repair change {table['solver_repair']['change']:+.2f}, "
                f"fixed {table['fixed']['change']:+.2f}, gap {gap['change']:+.2f} [{low:+.2f}, {high:+.2f}]."
            )
    lines.append("Rechecks per study (confirmed passes, timeouts passing on replay)")
    for name, trial in out["stability"].items():
        lines.append(
            f"  {name:12} {trial['passes_confirmed']}/{trial['passes']}    "
            f"{trial['timeouts_passing']}/{trial['timeouts']}"
        )
    lines.append("Fixed = repairs on identical base failures. Positive 1st TO means more timeouts.")
    lines.append("One comparison per study shown. Use --json for all contrasts and seed counts.")
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, help="Also check the study ZIP")
    p.add_argument(
        "--dev-only",
        action="store_true",
        help="Stop before reading independent and transfer counts",
    )
    p.add_argument(
        "--supplemental",
        action="store_true",
        help="Include supplementary experiments, model transfer, reproducibility checks and replay on a separate holdout",
    )
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    summary = reproduce(ROOT, args.archive, dev_only=args.dev_only, supplemental=args.supplemental)
    print(json.dumps(summary, indent=2) if args.json else display(summary))
