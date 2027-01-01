"""Standalone, offline HTML. Source code is excluded unless the caller opts in."""

import difflib
from html import escape
from pathlib import Path

from . import __version__
from .build import describe_pools
from .metrics import _pct, copy_caption, sampling_caption

_LABELS = {
    "first_rate": "First pass",
    "final_rate": "Final pass",
    "coverage": "First coverage",
    "final_coverage": "Final coverage",
    "first_timeout_rate": "First timeouts",
    "repair_task_macro": "Repair by task",
    "retry_task_macro": "Retry by task",
}
_STATUS = {
    "wrong_answer": "Wrong answer",
    "runtime_error": "Runtime error",
    "timeout": "Timeout",
    "output_limit": "Output limit",
    "invalid": "Invalid output",
    "pass": "Pass",
}
_REASONS = {
    "insufficient_gain": "gain below the required threshold",
    "first_answer_drop": "first-answer regression",
    "timeout_increase": "timeout increase",
    "fixed_repair_drop": "fixed repair rate fell beyond the limit",
    "fixed_repair_unavailable": "no observable baseline failures for fixed repair selection",
}


def _safe(value):
    return escape(str(value))


def _count(n, unit, plural=None):
    return f"{n:,} {unit if n == 1 else (plural or unit + 's')}"


def _page(title, subtitle, body, links, label):
    css = Path(__file__).with_name("report.css").read_text(encoding="utf-8")
    nav = "".join(f'<a href="#{key}">{_safe(text)}</a>' for key, text in links)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{_safe(title)} · CodeForge</title><style>{css}</style></head>
<body><main><header><div class="brand">
<svg viewBox="0 0 28 28" aria-hidden="true"><path d="M0 14 10 3l4 4-7 7 7 7-4 4zM28 14 18 3l-4 4 7 7-7 7 4 4z"/><path fill="var(--mark)" d="M10 14l4-4 4 4-4 4z"/></svg>
CodeForge <small>RL</small></div><nav aria-label="Sections">{nav}</nav></header>
<div class="hero"><div class="eyebrow">{_safe(label)}</div><h1>{_safe(title)}</h1>
<p>{_safe(subtitle)}</p></div>{body}
<footer><p>First and final pass rates count each trial once. Final passes include successful retries.
Coverage counts distinct problems solved at least once. Timeouts refer to first attempts.
A dash means there were no eligible observations.</p>
<p>Changes are in percentage points (pp). Intervals, when present, resample whole tasks in pairs.
They describe task variation for these recorded attempts. CodeForge-RL {_safe(__version__)}.</p></footer>
</main></body></html>"""


def repair_examples(rows, limit=3):
    """Small, bounded diffs. No task ID, statement, feedback or test data."""
    shown = []
    for r in rows:
        new = r.get("repair")
        if not new or r.get("retry_strategy", "repair") != "repair":
            continue
        a, b = r["first"]["code"], new["code"]
        if a.strip() == b.strip():
            continue
        if max(len(a), len(b)) > 8000 or max(a.count("\n"), b.count("\n")) > 140:
            continue
        lines = list(difflib.unified_diff(a.splitlines(), b.splitlines(), n=2, lineterm=""))[2:]
        if not lines:
            continue
        shown.append((r["split"], r["first"]["status"], new["status"], lines[:80], len(lines) > 80))
        if len(shown) >= limit:
            break
    return shown


def _diffs(examples, split):
    items = []
    for group, old, new, lines, cut in examples:
        if group != split:
            continue
        content = []
        for line in lines:
            kind = {"-": "bad", "+": "good"}.get(line[:1], "")
            content.append(f'<span class="{kind}">{_safe(line)}</span>')
        if cut:
            content.append("… diff truncated")
        items.append(
            f"<details><summary>Repair {len(items) + 1} · {_STATUS[old]} → {_STATUS[new]}</summary><pre><code>{''.join(content)}</code></pre></details>"
        )
    if not items:
        return ""
    return (
        '<div class="details gridline"><h3>Source changes</h3><p class="meta">Private preview. Programs may contain sensitive text.</p>'
        + "".join(items)
        + "</div>"
    )


def _table(labels, rows):
    head = "".join(f'<th scope="col">{_safe(label)}</th>' for label in labels)
    body = "".join(
        f'<tr><th scope="row">{_safe(row[0])}</th>'
        + "".join(
            f'<td data-label="{_safe(label)}">{value}</td>'
            for label, value in zip(labels[1:], row[1:])
        )
        + "</tr>"
        for row in rows
    )
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _delta(value, lower=False):
    color = "" if abs(value) < 1e-9 else ("good" if (value < 0) == lower else "bad")
    return f'<span class="{color}">{value:+.2f} pp</span>'


def _score(m, key):
    field = {
        "first_rate": "first_passes",
        "final_rate": "final_passes",
        "coverage": "first_covered_tasks",
        "final_coverage": "final_covered_tasks",
    }.get(key)
    denominator = m["tasks"] if "coverage" in key else m["attempts"]
    count = m[field] if field else m["first_statuses"].get("timeout", 0)
    return f"{_pct(m[key])}<small>{count:,} / {denominator:,}</small>"


def _metrics(data):
    comp = data.get("comparison")
    labels = ["Metric"]
    if comp:
        labels.append("Baseline")
    labels.append("Current")
    bounds = (comp or {}).get("bootstrap", {}).get("ci95_pp", {})
    if comp:
        labels.append("Change")
    if bounds:
        labels.append("95% interval")
    rows = []
    for key, label in _LABELS.items():
        if "coverage" in key and data["current"]["attempts"] == data["current"]["tasks"]:
            continue
        if key.endswith("_macro") and (not comp or key not in comp["delta_pp"]):
            continue
        row = [label]
        for source in ("baseline", "current"):
            if source in data:
                m = data[source]
                row.append(_pct(m[key]) if key.endswith("_macro") else _score(m, key))
        if comp:
            row.append(_delta(comp["delta_pp"][key], key == "first_timeout_rate"))
        if bounds:
            row.append(
                "—" if key not in bounds else f"{bounds[key][0]:+.2f} to {bounds[key][1]:+.2f} pp"
            )
        rows.append(row)
    text = _table(labels, rows)
    if "sampled_first" in data:
        sampled = data["sampled_first"]
        budgets = []
        for item in sampled["estimates"]:
            row = [f"pass@{item['k']}"]
            if comp:
                row.append(_pct(item["baseline"]))
            row.append(_pct(item["current"]))
            if comp:
                row.append(_delta(item["delta_pp"]))
            if bounds:
                interval = item.get("ci95_pp")
                row.append(f"{interval[0]:+.2f} to {interval[1]:+.2f} pp" if interval else "—")
            budgets.append(row)
        text += f'<p class="meta">{sampling_caption(sampled)}</p>'
        text += _table(["Budget", *labels[1:]], budgets)
    return text


def _distribution(data, phase):
    runs = [data[k] for k in ("baseline", "current") if k in data]
    counts = [m[phase + "_statuses"] for m in runs]
    totals = [sum(c.values()) for c in counts]
    if not any(totals):
        return '<div><h3>Second attempt</h3><p class="meta">No retries recorded.</p></div>'
    heading = "First-attempt errors" if phase == "first" else "Retry outcomes"
    unit = "Attempts" if phase == "first" else "Retries"
    text = (
        f'<div><h3>{heading}</h3><p class="meta">{unit} · '
        + " → ".join(f"{n:,}" for n in totals)
        + "</p>"
    )
    if phase == "first" and all(c.get("pass", 0) == n for c, n in zip(counts, totals)):
        return text + '<p class="rule">All first answers passed.</p></div>'
    for key, label in _STATUS.items():
        if key == "pass" and phase == "first":
            continue
        values = [c.get(key, 0) for c in counts]
        if not any(values):
            continue
        amounts = " → ".join(f"{v:,}" for v in values)
        text += f'<div class="label"><span>{label}</span><strong>{amounts}</strong></div>'
        for i, (n, total) in enumerate(zip(values, totals)):
            width = 100 * n / total if total else 0
            css = "old" if len(runs) == 2 and i == 0 else ""
            text += f'<div class="track" aria-hidden="true"><div class="bar {css}" style="width:{width:.4f}%"></div></div>'
    return text + "</div>"


def _diagnosis(comp):
    change = comp["transitions"]
    final = change["final"]
    lost = change["first_losses_by_new_error"]
    gains = change["first_gains_by_previous_error"]
    text = f"First answers gained {sum(gains.values()):,} passes and lost {sum(lost.values()):,}."
    if lost:
        key = sorted(lost, key=lambda k: (-lost[k], k))[0]
        text += f" The most frequent new error was {_STATUS[key].lower()} ({lost[key]:,})."
    text += f" Counting retries, {_count(final['gained'], 'trial')} gained a pass and {final['lost']:,} lost one."
    return f'<p class="summary">{text}</p>'


def _section(idx, name, split, data, examples):
    m = data["current"]
    comp = data.get("comparison")
    tag = ""
    warnings = ""
    if comp:
        check = comp["comparability"]
        status = check["status"]
        tag = f'<span class="tag {status}">Settings {status}</span>'
        if check["warnings"]:
            warnings += (
                '<p class="note"><strong>Descriptive comparison.</strong> '
                + ". ".join(map(_safe, check["warnings"]))
                + ".</p>"
            )
        for note in check["notes"]:
            warnings += f'<p class="meta">{_safe(note)}.</p>'
    elif data.get("separate_retry_adapter"):
        warnings = '<p class="meta">This two-stage policy uses a separate adapter for retries.</p>'
    section = f'<section id="{idx}"><div class="line"><h2>{_safe(name)}</h2>{tag}</div>'
    policy = (
        "No retries"
        if m["retry_strategy"] == "none"
        else "Retry policy · " + _safe(m["retry_strategy"])
    )
    section += f'<p class="meta">{split.title()} · {_count(m["tasks"], "task")} · {_count(m["attempts"], "attempt")} · {policy}</p>'
    section += warnings + _metrics(data)
    if comp:
        section += _diagnosis(comp)
    key = '<span class="old">Baseline</span>' if comp else ""
    section += f'<div class="key details">{key}<span>Current</span>Bars show the share of first answers or retries for each run.</div>'
    section += (
        '<div class="pair">'
        + _distribution(data, "first")
        + _distribution(data, "retry")
        + "</div>"
    )
    section += f'<p class="rule">Current run · {m["retries_attempted"]:,} of {_count(m["visible_failures"], "observable failure")} retried · {_count(m["copies"], "exact copy", "exact copies")} · {_count(m["hidden_only_failures"], "hidden-only failure")} on the first attempt.</p>'
    if m.get("first_timeout_rate") and "hidden_timeouts" in m:
        section += f'<p class="rule">First-answer timeouts · {m["public_timeouts"]:,} on public tests · {m["hidden_timeouts"]:,} after all public tests passed. Only a public failure can trigger a retry.</p>'
    if comp:
        if comp["fixed_repairs"]:
            section += '<p class="rule">Both models received identical failed programs and feedback. Repair by task weights each retried task equally.</p>'
            if caption := copy_caption(comp):
                section += f'<p class="rule">{escape(caption)}</p>'
        elif comp["fixed_inputs"]:
            section += '<p class="rule">Identical first programs and retry positions. The retry policies may use different inputs.</p>'
        elif m["retries_attempted"] or data["baseline"]["retries_attempted"]:
            section += '<p class="rule">The failure inputs or retry positions differ. These results cannot isolate a change in repair skill.</p>'
    return section + _diffs(examples, split) + "</section>"


def _curve(name, record):
    history = record["history"]
    grpo = record["method"] == "grpo"
    values = [100 * r["passes"] / r["rollouts"] if grpo else r["loss"] for r in history]
    low, high = min(values), max(values)

    def value(v):
        return f"{v:.2f}%" if grpo else f"{v:.4f}"

    # Preserve local extrema at every resolution, including the first and last batch.
    stride = max(1, (len(values) + 149) // 150)
    indices = {0, len(values) - 1}
    for start in range(0, len(values), stride):
        window = range(start, min(start + stride, len(values)))
        indices.update([min(window, key=values.__getitem__), max(window, key=values.__getitem__)])

    def point(i):
        x = 300 * i / (len(values) - 1) if len(values) > 1 else 150
        y = 94 - 84 * (values[i] - low) / (high - low) if high > low else 52
        return f"{x:.2f},{y:.2f}"

    points = " ".join(point(i) for i in sorted(indices))
    line = f'<polyline points="{points}" fill="none" stroke="var(--model)" stroke-width="2" vector-effect="non-scaling-stroke"/>'
    if len(values) == 1:
        line = '<circle cx="150" cy="52" r="4" fill="var(--model)"/>'
    title = "Rollout pass rate" if grpo else "Training loss"
    caption = f"{_safe(name)} · {title}"
    text = (
        f"{_count(len(history), 'batch', 'batches')} · {_count(record['steps'], 'optimizer step')}"
    )
    return f"""<figure><figcaption>{caption}</figcaption><small>{text}</small>
    <svg viewBox="0 0 300 105" preserveAspectRatio="none" role="img" aria-label="{caption}, minimum {value(low)}, maximum {value(high)}">
    <path d="M0 10H300 M0 52H300 M0 94H300" stroke="var(--rule)" fill="none"/>{line}</svg>
    <div class="line"><small>Start {value(values[0])}</small><strong>End {value(values[-1])}</strong></div>
    <small>Range {value(low)} – {value(high)}</small></figure>"""


def _overview(summary):
    comparisons = summary["comparisons"]
    data = [(name, next(iter(run["splits"].values()))) for name, run in comparisons.items()]
    base = data[0][1]["baseline"]
    fields = ["first_rate", "final_rate"]
    if base["tasks"] != base["attempts"]:
        fields.extend(["coverage", "final_coverage"])
    fields.append("first_timeout_rate")
    rows = [
        [name, *[_score(m, k) for k in fields]]
        for name, m in [("baseline", base), *((k, r["current"]) for k, r in data)]
    ]
    body = '<section id="overview"><h2>Checkpoints</h2>'
    if summary["mode"] == "demo":
        body += '<p class="note">Teaching example. The baseline repeats the failed program. The other retry uses a recorded correction. No model was trained or scored.</p>'
    elif any(item["comparison"]["comparability"]["status"] != "matched" for _, item in data):
        body += '<p class="note">Some runs have missing or unequal settings. Inspect each comparison before interpreting a change.</p>'
    body += _table(["Checkpoint", *[_LABELS[k] for k in fields]], rows)
    if summary.get("baseline_adapter"):
        body += '<p class="meta">The baseline uses a separate adapter for first answers and its own retries.</p>'
    if base["tasks"] == base["attempts"]:
        body += '<p class="meta">One trial per problem. Pass rates and task coverage coincide.</p>'
    if summary.get("fixed_unavailable"):
        body += '<p class="meta">The baseline had no observable failures for a fixed repair comparison.</p>'
    if "counts" in summary:
        counts = summary["counts"]
        body += (
            '<p class="meta">Training pools · '
            + " · ".join(f"{k.upper()} {counts[k]:,}" for k in ("sft", "dpo", "grpo", "review"))
            + "</p>"
        )
    if "data_audit" in summary:
        for i, line in enumerate(describe_pools(summary["data_audit"])):
            cls = "note" if i else "meta"
            body += f'<p class="{cls}">{_safe(line)}</p>'
    if "selection" in summary:
        pick = summary["selection"]
        cfg = pick["policy"]
        minimum = (
            f"at least {cfg['min_gain_pp']:g} pp" if cfg["min_gain_pp"] else "greater than zero"
        )
        body += f'<p class="summary">Development choice <strong>{_safe(pick["selected"])}</strong> · Require a {_LABELS[cfg["metric"]].lower()} gain {minimum}. Allow at most {cfg["max_first_drop_pp"]:g} pp first-pass loss and {cfg["max_timeout_increase_pp"]:g} pp more timeouts.</p>'
        if "max_fixed_repair_drop_pp" in cfg:
            limit = cfg["max_fixed_repair_drop_pp"]
            body += (
                f'<p class="meta">Allow at most {limit:g} pp loss on task-mean fixed repairs.</p>'
            )
        for name, info in pick["decisions"].items():
            if info.get("fixed_repair_delta_pp") is not None:
                change = info["fixed_repair_delta_pp"]
                body += f'<p class="meta">{_safe(name)} · fixed repair change {change:+.2f} pp.</p>'
            if info["reasons"]:
                body += (
                    f'<p class="meta">{_safe(name)} excluded · '
                    + ", ".join(_REASONS[r] for r in info["reasons"])
                    + ".</p>"
                )
    return body + "</section>"


def experiment_page(summary, examples):
    data = summary["comparisons"]
    split, first = next(iter(next(iter(data.values()))["splits"].items()))
    m = first["current"]
    label = {
        "demo": "Recorded example",
        "live": "Local experiment",
        "replay": "Recorded trajectories",
    }[summary["mode"]]
    links = [("overview", "Checkpoints")]
    body = _overview(summary)
    curves = [
        _curve(name, record)
        for name, record in summary["training"].items()
        if record.get("history")
    ]
    if curves:
        links.append(("training", "Training"))
        body += (
            '<section id="training"><h2>Training by batch</h2><p class="meta">Each curve uses its own range. GRPO shows the share of passing rollouts per batch.</p><div class="curves">'
            + "".join(curves)
            + "</div></section>"
        )
    for group, title in (("comparisons", "Solving"), ("fixed", "Fixed repairs")):
        if summary[group]:
            links.append((group + "0", title))
        for i, (name, run) in enumerate(summary[group].items()):
            display = name + (" · frozen failures" if group == "fixed" else " vs. baseline")
            body += _section(
                group + str(i),
                display,
                split,
                run["splits"][split],
                examples.get(name, []) if group != "fixed" else [],
            )
    return _page(
        "Solving and repair",
        f"{_count(m['tasks'], 'task')} · {_count(m['attempts'], 'trial')} per checkpoint · {split.title()} split",
        body,
        links,
        label,
    )


def evaluation_page(result, examples):
    links = []
    body = ""
    for split, data in result["splits"].items():
        links.append((split, split.title()))
        body += _section(split, split.title() + " results", split, data, examples)
    return _page(
        "Code evaluation",
        "First answers, retries and task coverage for each split.",
        body,
        links,
        "Execution results",
    )
