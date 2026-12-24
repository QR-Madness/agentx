"""Compare two sets of saved ``eval_recall`` runs (pure: no Django, no store, no model).

``eval_recall --compare BASELINE_DIR CANDIDATE_DIR`` reads the run files of two
directories and hands them here. Each directory holds one or more runs of the same
arms on one memory store; the question is whether the candidate is no worse than the
baseline.

The rules, per arm that every run compared ran in the same way:

- **Quality** (MRR and each recall@k, overall): each side's mean, lowest and highest
  over its runs. The baseline's noise is its highest minus its lowest. The candidate
  passes when its mean is no lower than the baseline's mean minus that noise.
- **Abstention** on the negative queries is reported the same way, without a verdict.
- **Latency**: the per-query latencies of each side's runs are pooled. The candidate
  passes when its pooled p95 is no higher than the baseline's.
- **Per category**: each side's means, for explanation, without verdicts.

The runs compared must have been made the same way: the same corpus and number of
queries, the same ``flags`` ``top_k``, ``negative_k``, ``only`` and ``category``, and the
same ``base_settings``; only ``memory_store`` differs. The gate passes when every
verdict passes. What cannot be compared is refused with a
:class:`CompareError` that says what is wrong; what only some runs share (arms, k
values) is compared where it is shared and the rest is named as left out.
"""

from __future__ import annotations

import json
from statistics import mean
from typing import Any

from .recall_scoring import _percentile

TOLERANCE = 1e-9  # float error allowed in every verdict


class CompareError(ValueError):
    """The two sets of runs cannot be compared; the message says why."""


def _label(run: dict, index: int) -> str:
    return str(run.get("run_id") or f"run {index + 1}")


def _store_of(side: str, runs: list[dict]) -> str:
    """The one store a side's runs name; refuses none, a missing name or a mixture."""
    if not runs:
        raise CompareError(f"the {side} directory holds no eval_recall run file")
    stores: dict[str, list[str]] = {}
    for i, run in enumerate(runs):
        store = run.get("memory_store")
        if not store:
            raise CompareError(
                f"{side} run {_label(run, i)} names no memory store (it was saved before "
                "the harness recorded one); run it again"
            )
        stores.setdefault(str(store), []).append(_label(run, i))
    if len(stores) > 1:
        named = "; ".join(f"{s}: {', '.join(labels)}" for s, labels in sorted(stores.items()))
        raise CompareError(f"the {side} runs name different memory stores ({named})")
    return next(iter(stores))


def _corpus_key(run: dict) -> tuple:
    corpus = run.get("corpus") or {}
    categories = corpus.get("categories") or {}
    return (
        corpus.get("name"), corpus.get("facts"), corpus.get("entities"), corpus.get("turns"),
        corpus.get("queries"), tuple(sorted(categories.items())),
    )


def _describe_corpus(key: tuple) -> str:
    name, facts, entities, turns, queries, categories = key
    cats = ", ".join(f"{c} {n}" for c, n in categories)
    return (f"{name} ({facts} facts, {entities} entities, {turns} turns, "
            f"{queries} queries: {cats})")


# The run flags that must agree between the runs compared.
SAME_FLAGS = ("top_k", "negative_k", "only", "category")
# Keys of ``base_settings`` that differ by store and so are not compared. None does:
# every recall setting the run records means the same on either store, and the store
# itself is the run's top-level ``memory_store``.
STORE_SPECIFIC_SETTINGS: tuple[str, ...] = ()
_ABSENT = "<absent>"


def _made_differently(everything: list[tuple[str, int, dict]]) -> list[str]:
    """Each flag or base setting on which the runs differ, with its values per run."""
    def grouped(name: str, value_of) -> str | None:
        groups: dict[str, list[str]] = {}
        for side, i, run in everything:
            groups.setdefault(json.dumps(value_of(run), sort_keys=True, default=str),
                              []).append(f"{side} {_label(run, i)}")
        if len(groups) < 2:
            return None
        return f"{name} is " + ", ".join(f"{v} in {', '.join(labels)}" for v, labels in groups.items())

    found: list[str] = []
    for flag in SAME_FLAGS:
        line = grouped(f"flags.{flag}",
                       lambda run, f=flag: (run.get("flags") or {}).get(f, _ABSENT))
        if line:
            found.append(line)
    keys = sorted(set().union(*((run.get("base_settings") or {}) for _, _, run in everything))
                  - set(STORE_SPECIFIC_SETTINGS))
    for key in keys:
        line = grouped(f"base_settings.{key}",
                       lambda run, k=key: (run.get("base_settings") or {}).get(k, _ABSENT))
        if line:
            found.append(line)
    return found


def _arm_signature(arm: dict) -> tuple:
    return (bool(arm.get("use_recall_layer")),
            tuple(sorted((arm.get("overrides") or {}).items())))


def _ok_arms(run: dict) -> dict[str, dict]:
    return {a["name"]: a for a in run.get("arms") or [] if a.get("status") == "OK" and a.get("metrics")}


def _spread(values: list[float]) -> dict:
    return {"mean": mean(values), "lowest": min(values), "highest": max(values)}


def _latencies(arm: dict) -> list[float]:
    return sorted(r["latency_ms"] for r in arm.get("queries") or [] if r.get("latency_ms") is not None)


def _metric_names(ks: list[int]) -> list[str]:
    return ["mrr", *(f"recall@{k}" for k in ks)]


def compare_runs(baseline: list[dict], candidate: list[dict]) -> dict:
    """Compare the candidate's runs with the baseline's; returns the comparison.

    Raises :class:`CompareError` for runs that cannot be compared: an empty side, a
    run naming no store, a side whose runs name different stores, both sides naming
    the same store, a baseline of fewer than two runs, runs over different corpora or
    numbers of queries, runs made with different flags or base settings, no arm or k
    value that every run shares, or nothing left to judge: no quality measure scored
    in every run, or no arm with query latencies in every run.
    """
    base_store = _store_of("baseline", baseline)
    cand_store = _store_of("candidate", candidate)
    if base_store == cand_store:
        raise CompareError(
            f"both directories hold runs on the {base_store} store; the comparison is "
            "between two stores"
        )
    if len(baseline) < 2:
        raise CompareError(
            f"the baseline holds {len(baseline)} run; its run-to-run noise needs at least two"
        )

    everything = [("baseline", i, r) for i, r in enumerate(baseline)] + \
                 [("candidate", i, r) for i, r in enumerate(candidate)]

    corpora: dict[tuple, list[str]] = {}
    for side, i, run in everything:
        corpora.setdefault(_corpus_key(run), []).append(f"{side} {_label(run, i)}")
    if len(corpora) > 1:
        named = "; ".join(f"{_describe_corpus(k)}: {', '.join(v)}" for k, v in corpora.items())
        raise CompareError(f"the runs differ in their corpus or number of queries ({named})")
    corpus_key = next(iter(corpora))

    differences = _made_differently(everything)
    if differences:
        raise CompareError("the runs were not made the same way: " + "; ".join(differences))

    left_out: list[str] = []

    # k values every run scored.
    k_sets = [set((run.get("flags") or {}).get("ks") or []) for _, _, run in everything]
    ks = sorted(set.intersection(*k_sets))
    for k in sorted(set.union(*k_sets) - set(ks)):
        left_out.append(f"recall@{k}: not scored in every run")
    if not ks:
        raise CompareError("no k value is scored in every run")

    # Arms every run ran, and ran with the same configuration.
    per_run_arms = [_ok_arms(run) for _, _, run in everything]
    every_name = sorted(set().union(*per_run_arms))
    arms: list[str] = []
    for name in every_name:
        if not all(name in ran for ran in per_run_arms):
            left_out.append(f"arm {name}: not run (or skipped) in every run")
            continue
        if len({_arm_signature(ran[name]) for ran in per_run_arms}) > 1:
            left_out.append(f"arm {name}: run with different settings across the runs")
            continue
        arms.append(name)
    if not arms:
        raise CompareError("no arm was run in the same way by every run" + (
            f" ({'; '.join(left_out)})" if left_out else ""))

    base_arms = per_run_arms[:len(baseline)]
    cand_arms = per_run_arms[len(baseline):]
    metrics = _metric_names(ks)

    quality: list[dict] = []
    abstention: list[dict] = []
    latency: list[dict] = []
    by_category: dict[str, dict] = {}
    misses: list[str] = []

    for name in arms:
        b_runs = [ran[name] for ran in base_arms]
        c_runs = [ran[name] for ran in cand_arms]

        for metric in metrics:
            b_vals = [a["metrics"].get(metric) for a in b_runs]
            c_vals = [a["metrics"].get(metric) for a in c_runs]
            if any(v is None for v in b_vals + c_vals):
                left_out.append(f"arm {name} {metric}: not scored in some run")
                continue
            b, c = _spread(b_vals), _spread(c_vals)
            noise = b["highest"] - b["lowest"]
            floor = b["mean"] - noise
            passed = c["mean"] >= floor - TOLERANCE
            quality.append({"arm": name, "metric": metric, "baseline": {**b, "noise": noise},
                            "candidate": c, "floor": floor,
                            "verdict": "PASS" if passed else "MISS"})
            if not passed:
                misses.append(f"{name} {metric}: candidate mean {c['mean']:.4f} is below the "
                              f"floor {floor:.4f} (baseline mean {b['mean']:.4f} less noise "
                              f"{noise:.4f})")

        b_abs = [a["metrics"].get("abstention_pass_rate") for a in b_runs]
        c_abs = [a["metrics"].get("abstention_pass_rate") for a in c_runs]
        if all(v is not None for v in b_abs + c_abs):
            abstention.append({"arm": name, "baseline": _spread(b_abs), "candidate": _spread(c_abs)})

        b_timed = [_latencies(a) for a in b_runs]
        c_timed = [_latencies(a) for a in c_runs]
        if not all(b_timed + c_timed):
            left_out.append(f"arm {name} latency: no query latencies in some run")
        else:
            b_pool = sorted(x for timed in b_timed for x in timed)
            c_pool = sorted(x for timed in c_timed for x in timed)
            b_run_p95 = [_percentile(timed, 95) for timed in b_timed]
            c_run_p95 = [_percentile(timed, 95) for timed in c_timed]
            b_p95, c_p95 = _percentile(b_pool, 95), _percentile(c_pool, 95)
            lat_passed = c_p95 <= b_p95 + TOLERANCE
            latency.append({
                "arm": name,
                "baseline": {"samples": len(b_pool), "p50": _percentile(b_pool, 50), "p95": b_p95,
                             "run_p95_lowest": min(b_run_p95), "run_p95_highest": max(b_run_p95)},
                "candidate": {"samples": len(c_pool), "p50": _percentile(c_pool, 50), "p95": c_p95,
                              "run_p95_lowest": min(c_run_p95), "run_p95_highest": max(c_run_p95)},
                "verdict": "PASS" if lat_passed else "MISS",
            })
            if not lat_passed:
                misses.append(f"{name} p95 latency: candidate {c_p95:.1f} ms is above the "
                              f"baseline's {b_p95:.1f} ms")

        cats: dict[str, dict] = {}
        for cat in sorted(set().union(*((a["metrics"].get("by_category") or {}) for a in b_runs + c_runs))):
            row: dict[str, dict] = {}
            for metric in [*metrics, "abstention_pass_rate"]:
                b_vals = [((a["metrics"].get("by_category") or {}).get(cat) or {}).get(metric) for a in b_runs]
                c_vals = [((a["metrics"].get("by_category") or {}).get(cat) or {}).get(metric) for a in c_runs]
                b_nums = [float(v) for v in b_vals if v is not None]
                c_nums = [float(v) for v in c_vals if v is not None]
                if len(b_nums) < len(b_vals) or len(c_nums) < len(c_vals):
                    continue
                row[metric] = {"baseline": mean(b_nums), "candidate": mean(c_nums)}
            if row:
                cats[cat] = row
        by_category[name] = cats

    # A gate with nothing on one of its two sides would pass on the other alone.
    if not quality:
        raise CompareError("no quality measure is scored in every run of an arm they share")
    if not latency:
        raise CompareError("no arm has query latencies in every run")

    return {
        "baseline": {"store": base_store, "runs": [_label(r, i) for i, r in enumerate(baseline)]},
        "candidate": {"store": cand_store, "runs": [_label(r, i) for i, r in enumerate(candidate)]},
        "corpus": _describe_corpus(corpus_key),
        "ks": ks,
        "arms": arms,
        "left_out": left_out,
        "quality": quality,
        "abstention": abstention,
        "latency": latency,
        "by_category": by_category,
        "misses": misses,
        "gate": "MISS" if misses else "PASS",
    }


def _fmt(s: dict) -> str:
    return f"{s['mean']:.4f} [{s['lowest']:.4f}–{s['highest']:.4f}]"


def format_comparison(result: dict[str, Any]) -> list[str]:
    """The comparison as printable lines, ending with the ``GATE:`` line."""
    b, c = result["baseline"], result["candidate"]
    lines = [
        f"Recall comparison — baseline {b['store']} ({len(b['runs'])} runs) vs "
        f"candidate {c['store']} ({len(c['runs'])} runs)",
        f"  corpus {result['corpus']}",
        f"  arms {', '.join(result['arms'])}; k {', '.join(str(k) for k in result['ks'])}",
    ]
    for item in result["left_out"]:
        lines.append(f"  left out: {item}")

    width = max(len(a) for a in result["arms"])
    lines += ["", "Quality — mean [lowest–highest]; floor = baseline mean − baseline noise"]
    for q in result["quality"]:
        lines.append(
            f"  {q['arm']:<{width}}  {q['metric']:<10}  baseline {_fmt(q['baseline'])}  "
            f"candidate {_fmt(q['candidate'])}  floor {q['floor']:.4f}  {q['verdict']}")
    if result["abstention"]:
        lines += ["", "Abstention on negative queries — reported, no verdict"]
        for a in result["abstention"]:
            lines.append(f"  {a['arm']:<{width}}  baseline {_fmt(a['baseline'])}  "
                         f"candidate {_fmt(a['candidate'])}")
    lines += ["", "Latency — pooled per-query ms; [lowest–highest per-run p95]"]
    for lat in result["latency"]:
        lb, lc = lat["baseline"], lat["candidate"]
        lines.append(
            f"  {lat['arm']:<{width}}  p95         "
            f"baseline p50 {lb['p50']:.1f} p95 {lb['p95']:.1f} "
            f"[{lb['run_p95_lowest']:.1f}–{lb['run_p95_highest']:.1f}]  "
            f"candidate p50 {lc['p50']:.1f} p95 {lc['p95']:.1f} "
            f"[{lc['run_p95_lowest']:.1f}–{lc['run_p95_highest']:.1f}]  {lat['verdict']}")
    lines += ["", "Per category — means, baseline → candidate, no verdict"]
    for arm, cats in result["by_category"].items():
        for cat, row in cats.items():
            parts = "  ".join(f"{m} {v['baseline']:.4f} → {v['candidate']:.4f}" for m, v in row.items())
            lines.append(f"  {arm:<{width}}  {cat:<10}  {parts}")
    lines.append("")
    if result["misses"]:
        lines.append("GATE: MISS")
        lines += [f"  miss: {m}" for m in result["misses"]]
    else:
        lines.append("GATE: PASS")
    return lines
