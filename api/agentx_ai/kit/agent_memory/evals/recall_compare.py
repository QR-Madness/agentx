"""Compare two sets of saved ``eval_recall`` runs (pure: no Django, no store, no model).

``eval_recall --compare BASELINE_DIR CANDIDATE_DIR`` reads the run files of two
directories and hands them here. Each directory is one side: runs of one build, made one
way. The question is whether the candidate is no worse than the baseline, whatever the
difference between them is: a change against what it changes, a setting against another
value of it, one store against another.

**What must agree.** Every run compared measures the same thing (`_measures`): the same
corpus and queries, and the same number of results asked for. Within a side the runs were
also made the same way (`_made`): the version, the store, the embedder, the language
model, the settings. A side that mixes two ways of recall has no run-to-run noise to speak
of. Between the sides that may differ, and each difference is named: it is what is being
compared, or a mistake. A base setting that no compared arm took from its run is named as
that, since an arm sets some for itself.

An arm is compared when every run ran it, and each side ran it in one way. If the two ways
differ, that is named and compared too: an arm that the change redefined, or one whose
cross-encoder no longer loads, is what the comparison is for.

The rules, per arm:

- **Quality** (MRR and each recall@k, overall). The baseline's noise is its highest run
  less its lowest. The candidate passes when its mean is no lower than the baseline's mean
  less that noise and less `QUALITY_ALLOWED`.
- **Latency** (p50 and p95). Each side is represented by the lowest value of its runs,
  because a busy machine only ever adds time. The candidate passes when neither is more
  than `LATENCY_ALLOWED` above the baseline's, provided that the runs show no sign that the
  machine was in use: that no arm's p50 or p95 differs between a side's own runs by more
  than the same share. If one does, the widest such spread is allowed on top, and a
  candidate below that is not judged. Nothing is judged when a side has a single run, or
  when the sides were not made in turn: each needs a run between the other's first and
  last, or a load during one side's runs alone would look like a difference. A load too
  light to show in the runs goes unseen. An arm that asks a language model is not judged:
  it waits for a provider.
- **Abstention** on the negative queries and the means **per category** are reported
  without a verdict.

The gate passes when every verdict passes. What cannot be compared is refused with a
:class:`CompareError` that says what is wrong. What only some runs share (arms, k values)
is left out by name, and the gate's own line says so, as it does when latency was not
judged, or only in part.

The rules were tried on the thirty runs saved for the memory stores' parity gate
(2026-12-23 and 24), by comparing runs of a store with other runs of the same store, two
or three a side. None of the 120 comparisons that were made in turn named an arm as slower.
Ten of the runs were made for latency, on a machine that came into use during the last
three. Of their 40 comparisons in turn, 2 were judged in full, and those noticed a
candidate slowed by 25 %; 34 noticed one 1.5 times as slow, and all 40 one twice as slow.
The other twenty runs were made on a machine in use: 13 of their 80 comparisons noticed a
candidate twice as slow. Quality missed in none of the 200 comparisons of runs made since
entity-centric recall returns its facts in a set order, and in 7 of the 100 before.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from statistics import mean
from typing import Any

from .recall_scoring import _percentile

TOLERANCE = 1e-9  # float error allowed in every verdict
# In the built-in corpus (46 scored queries), one answer that slips one place, from the
# seventh or lower. Two runs of a build can differ by that, and two others not.
QUALITY_ALLOWED = 0.0005
LATENCY_ALLOWED = 0.20  # how far the candidate's lowest value may lie above the baseline's
PERCENTILES = (50, 95)
_ABSENT = "<not recorded>"
_NAMED = 5  # how many queries a refusal names


class CompareError(ValueError):
    """The two sets of runs cannot be compared; the message says why."""


def _label(run: dict, index: int) -> str:
    return str(run.get("run_id") or f"run {index + 1}")


def _corpus(run: dict) -> str:
    held = run.get("corpus") or {}
    return "{} ({} facts, {} entities, {} turns)".format(*(held.get(key) for key in ("name", "facts", "entities", "turns")))


def _queries(run: dict) -> set[str]:
    """The queries a run asked, each with its category."""
    return {f"{q.get('name')} ({q.get('category')})" for arm in run.get("arms") or [] for q in arm.get("queries") or []}


def _ks(run: dict) -> list[int]:
    return (run.get("flags") or {}).get("ks") or []


def _measures(run: dict) -> dict[str, Any]:
    """What a run measures, by name, beside its queries: all of it agrees in every run."""
    flags = run.get("flags") or {}
    return {
        "the corpus": _corpus(run),
        # The harness asks recall for enough results to score the highest k, and recall
        # searches the wider for it.
        "the number of results asked for": max([*_ks(run), flags.get("top_k") or 0]),
        "flags.negative_k": flags.get("negative_k", _ABSENT),
        "pipeline_version": run.get("pipeline_version", _ABSENT),
    }


def _made(run: dict) -> dict[str, Any]:
    """How a run was made, by name: it agrees within a side."""
    settings = {f"base_settings.{key}": value for key, value in (run.get("base_settings") or {}).items()}
    return {"memory_store": run.get("memory_store") or _ABSENT, "version": run.get("version") or _ABSENT,
            "embedder": run.get("embedder") or _ABSENT, "llm_model": (run.get("flags") or {}).get("llm_model"), **settings}


def _conversations_beside(run: dict) -> Any:
    """How many conversations of others the store held during a run. It grows by itself on a
    store in use, so it is named when it differs, and never a reason to refuse."""
    flags = run.get("flags") or {}
    return 0 if flags.get("snapshot") or flags.get("wipe") else run.get("cluster_conversations_at_start", _ABSENT)


def _groups(runs: list[tuple[str, dict]], value_of: Callable[[dict], Any]) -> dict[str, list[str]]:
    """The runs' labels, by the value each run has."""
    groups: dict[str, list[str]] = {}
    for label, run in runs:
        groups.setdefault(json.dumps(value_of(run), sort_keys=True, default=str), []).append(label)
    return groups


def _disagreements(runs: list[tuple[str, dict]], values_of: Callable[[dict], dict[str, Any]]) -> list[str]:
    """What the runs do not agree on, each with the value every run has."""
    found = []
    for name in sorted(set().union(*(values_of(run) for _, run in runs))):
        groups = _groups(runs, lambda run, n=name: values_of(run).get(n, _ABSENT))
        if len(groups) > 1:
            found.append(f"{name} is " + ", ".join(f"{value} in {', '.join(labels)}" for value, labels in groups.items()))
    return found


def _refuse_what_measures_otherwise(everything: list[tuple[str, dict]]) -> None:
    """Refuse runs that do not all measure the same thing."""
    wrong = _disagreements(everything, _measures)
    asked = [_queries(run) for _, run in everything]
    not_shared = sorted(set().union(*asked) - set.intersection(*asked))
    if not_shared:
        wrong.append(f"{len(not_shared)} queries were not asked in every run: {', '.join(not_shared[:_NAMED])}"
                     + (", …" if len(not_shared) > _NAMED else ""))
    # Older runs do not record what the corpus said, only its names and sizes.
    known = [(label, run) for label, run in everything if (run.get("corpus") or {}).get("digest")]
    contents = _groups(known, lambda run: run["corpus"]["digest"])
    if len(contents) > 1:
        wrong.append("the corpus says something else in " + " than in ".join(", ".join(labels) for labels in contents.values()))
    if wrong:
        raise CompareError("the runs do not measure the same thing: " + "; ".join(wrong))


def _side(side: str, runs: list[dict]) -> dict[str, Any]:
    """How a side's runs were all made; refuses a side that mixes two ways."""
    if not runs:
        raise CompareError(f"the {side} directory holds no eval_recall run file")
    mixed = _disagreements([(_label(run, i), run) for i, run in enumerate(runs)], _made)
    if mixed:
        raise CompareError(f"the {side} runs were not all made the same way: " + "; ".join(mixed))
    return _made(runs[0])


def _ok_arms(run: dict) -> dict[str, dict]:
    return {a["name"]: a for a in run.get("arms") or [] if a.get("status") == "OK" and a.get("metrics")}


def _no_encoder(arm: dict) -> bool:
    """Whether the arm's cross-encoder failed to load (it is None where none was asked for)."""
    return arm.get("cross_encoder_loaded") is False


def _ways(runs: list[dict], name: str) -> list[dict[str, Any]]:
    """How each run ran an arm, by name: it agrees within a side. A setting that the arm set
    for itself in any of the runs is there with the value in force in each."""
    ran = [(run.get("base_settings") or {}, _ok_arms(run)[name]) for run in runs]
    set_by_some = sorted({key for _, arm in ran for key in arm.get("overrides") or {}})
    return [{"use_recall_layer": bool(arm.get("use_recall_layer")),
             "cross-encoder": "failed to load" if _no_encoder(arm) else "as set",
             **{key: {**base, **(arm.get("overrides") or {})}.get(key, _ABSENT) for key in set_by_some}}
            for base, arm in ran]


def _asks_a_model(arm: dict) -> bool:
    """Whether the arm asks a language model (HyDE, self-query, a restated follow-up)."""
    set_by_arm = arm.get("overrides") or {}
    return bool(set_by_arm.get("recall_enable_hyde") or set_by_arm.get("recall_enable_self_query")
                or set_by_arm.get("recall_formulate_enabled"))


def _took(arm: dict, name: str) -> bool:
    """Whether an arm took this base setting from its run. It did not when it set its own,
    nor, for one of the recall layer's (``recall_*``), when it ran without that layer."""
    setting = name.removeprefix("base_settings.")
    return setting == name or (setting not in (arm.get("overrides") or {})
                               and (bool(arm.get("use_recall_layer")) or not setting.startswith("recall_")))


def _differences(of: str, was: dict[str, Any], now: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"name": of + name, "baseline": was.get(name, _ABSENT), "candidate": now.get(name, _ABSENT), "in_use": True}
            for name in dict.fromkeys([*was, *now]) if was.get(name, _ABSENT) != now.get(name, _ABSENT)]


def _spread(values: list[float]) -> dict:
    return {"mean": mean(values), "lowest": min(values), "highest": max(values)}


def _run_percentiles(arm: dict) -> dict[int, float] | None:
    """One run's latency percentiles for an arm, or None when it timed no query."""
    timed = sorted(r["latency_ms"] for r in arm.get("queries") or [] if r.get("latency_ms") is not None)
    return {p: _percentile(timed, p) for p in PERCENTILES} if timed else None


def _allowed(timed: dict[str, dict[str, list[dict[int, float]]]], made_at: dict[str, list[str]]) -> tuple[float | None, str | None]:
    """How much slower than the baseline a candidate may be, as a share of it, and why that is
    more than `LATENCY_ALLOWED`; or None, and why nothing can be said."""
    alone = [side for side, times in made_at.items() if len(times) < 2]
    if alone:
        return None, f"the {' and the '.join(alone)} has one run, which cannot show whether the machine was quiet"
    if not all(all(times) for times in made_at.values()):
        return None, "not every run records when it was made"
    for side, other in (("baseline", "candidate"), ("candidate", "baseline")):
        if not any(min(made_at[side]) < when < max(made_at[side]) for when in made_at[other]):
            return None, (f"no run of the {other} was made between the {side}'s first and last, so a load during those alone "
                          "would look like a difference. Run the sides in turn (A, B, A, B, …)")
    apart = {
        (side, name, p): max(run[p] for run in per_run) / max(min(run[p] for run in per_run), TOLERANCE)
        for name, by_side in timed.items() for side, per_run in by_side.items() for p in PERCENTILES
    }
    side, name, p = widest = max(apart, key=lambda key: apart[key])
    if apart[widest] <= 1 + LATENCY_ALLOWED + TOLERANCE:
        return LATENCY_ALLOWED, None
    allowed = apart[widest] * (1 + LATENCY_ALLOWED) - 1
    return allowed, (f"the machine was in use, or the build's own latency is uneven: the {side}'s own runs of {name} differ by "
                     f"{100 * (apart[widest] - 1):.0f} % in p{p}. "
                     f"With that and the usual {100 * LATENCY_ALLOWED:.0f} %, only a candidate more than {100 * allowed:.0f} % slower is "
                     "called slower. Run both again on an idle machine, in turn")


def _latency(
    sides: dict[str, list[dict[str, dict]]], made_at: dict[str, list[str]], arms: list[str], left_out: list[str],
) -> dict[str, Any]:
    """Each arm's latency on both sides, how much slower the candidate may be, and what
    limits the verdicts. An arm has one when it is slower than that, or when nothing does."""
    rows: list[dict[str, Any]] = []
    own: dict[str, dict[str, list[dict[int, float]]]] = {}  # of the arms that wait for no one
    for name in arms:
        found = {side: [_run_percentiles(run[name]) for run in runs] for side, runs in sides.items()}
        if any(p is None for per_run in found.values() for p in per_run):
            left_out.append(f"arm {name} latency: no query latencies in some run")
            continue
        timed = {side: [p for p in per_run if p] for side, per_run in found.items()}
        row: dict[str, Any] = {"arm": name, "waits": any(_asks_a_model(run[name]) for runs in sides.values() for run in runs)}
        for side, per_run in timed.items():
            row[side] = {f"p{p}": {"lowest": min(r[p] for r in per_run), "highest": max(r[p] for r in per_run)}
                         for p in PERCENTILES}
        row["ratio"] = {f"p{p}": row["candidate"][f"p{p}"]["lowest"] / max(row["baseline"][f"p{p}"]["lowest"], TOLERANCE)
                        for p in PERCENTILES}
        rows.append(row)
        if row["waits"]:
            left_out.append(f"arm {name} latency: it waits for a language model")
        else:
            own[name] = timed

    if own:
        allowed, limit = _allowed(own, made_at)
    else:
        allowed, limit = None, ("every arm waits for a language model" if rows else "no arm has query latencies in every run")
    for row in rows:
        if allowed is None or row["waits"]:
            continue
        slower = [p for p, ratio in row["ratio"].items() if ratio > 1 + allowed + TOLERANCE]
        if slower or not limit:
            row.update(slower=slower, verdict="MISS" if slower else "PASS")
    return {"latency": rows, "latency_allowed": allowed, "latency_limit": limit}


def compare_runs(baseline: list[dict], candidate: list[dict]) -> dict:
    """Compare the candidate's runs with the baseline's; returns the comparison.

    Raises :class:`CompareError` for runs that cannot be compared: an empty side, a run
    given twice, a side whose runs were not all made the same way, a baseline of fewer than
    two runs, runs that do not measure the same thing, no k value or arm to compare, or no
    quality measure scored in every run.
    """
    given = {"baseline": baseline, "candidate": candidate}
    made = {side: _side(side, runs) for side, runs in given.items()}
    times = Counter(str(run["run_id"]) for runs in given.values() for run in runs if run.get("run_id"))
    twice = sorted(run_id for run_id, n in times.items() if n > 1)
    if twice:
        raise CompareError(f"the same run is given more than once: {', '.join(twice)}")
    if len(baseline) < 2:
        raise CompareError(
            f"the baseline holds {len(baseline)} run; its run-to-run noise needs at least two"
        )
    everything = [(f"{side} {_label(run, i)}", run) for side, runs in given.items() for i, run in enumerate(runs)]
    _refuse_what_measures_otherwise(everything)
    left_out: list[str] = []

    # k values every run scored.
    k_sets = [set(_ks(run)) for _, run in everything]
    ks = sorted(set.intersection(*k_sets))
    for k in sorted(set.union(*k_sets) - set(ks)):
        left_out.append(f"recall@{k}: not scored in every run")
    if not ks:
        raise CompareError("no k value is scored in every run")

    # Arms every run ran, and each side in one way.
    sides = {side: [_ok_arms(run) for run in runs] for side, runs in given.items()}
    per_run_arms = [*sides["baseline"], *sides["candidate"]]
    arms: list[str] = []
    arm_differences: list[dict[str, Any]] = []
    for name in sorted(set().union(*per_run_arms)):
        if not all(name in ran for ran in per_run_arms):
            left_out.append(f"arm {name}: not run (or skipped) in every run")
            continue
        ways = _ways([run for _, run in everything], name)
        by_side = {"baseline": ways[:len(baseline)], "candidate": ways[len(baseline):]}
        mixed = [f"within the {side} {what}" for side, runs in given.items() for what in _disagreements(
            [(_label(run, i), way) for i, (run, way) in enumerate(zip(runs, by_side[side], strict=True))], dict)]
        if mixed:
            left_out.append(f"arm {name}: {'; '.join(mixed)}")
        else:
            arms.append(name)
            arm_differences += _differences(f"arm {name}: ", by_side["baseline"][0], by_side["candidate"][0])
    if not arms:
        raise CompareError("no arm was run by every run, and by each side in one way" + (
            f" ({'; '.join(left_out)})" if left_out else ""))

    differences = _differences("", made["baseline"], made["candidate"])
    for difference in differences:
        difference["in_use"] = any(_took(ran[arm], difference["name"]) for ran in per_run_arms for arm in arms)
    beside = {side: ", ".join(sorted({str(_conversations_beside(run)) for run in runs})) for side, runs in given.items()}
    if beside["baseline"] != beside["candidate"]:
        differences.append({"name": "conversations of others in the store", **beside, "in_use": True})
    differences += arm_differences
    notes = []
    if len(baseline) == 2:
        notes.append("two baseline runs are a weak measure of noise; make three or more")
    without = [name for name in arms if all(_no_encoder(ran[name]) for ran in per_run_arms)]
    if without:
        notes.append(f"the cross-encoder failed to load in every run of {', '.join(without)}")

    metrics = ["mrr", *(f"recall@{k}" for k in ks)]

    quality: list[dict] = []
    abstention: list[dict] = []
    by_category: dict[str, dict] = {}
    misses: list[str] = []

    for name in arms:
        b_runs = [ran[name] for ran in sides["baseline"]]
        c_runs = [ran[name] for ran in sides["candidate"]]

        for metric in metrics:
            b_vals = [a["metrics"].get(metric) for a in b_runs]
            c_vals = [a["metrics"].get(metric) for a in c_runs]
            if any(v is None for v in b_vals + c_vals):
                left_out.append(f"arm {name} {metric}: not scored in some run")
                continue
            b, c = _spread(b_vals), _spread(c_vals)
            noise = b["highest"] - b["lowest"]
            floor = b["mean"] - noise - QUALITY_ALLOWED
            passed = c["mean"] >= floor - TOLERANCE
            quality.append({"arm": name, "metric": metric, "baseline": {**b, "noise": noise},
                            "candidate": c, "floor": floor,
                            "verdict": "PASS" if passed else "MISS"})
            if not passed:
                misses.append(f"{name} {metric}: candidate mean {c['mean']:.4f} is below the "
                              f"floor {floor:.4f} (baseline mean {b['mean']:.4f} less noise "
                              f"{noise:.4f} and {QUALITY_ALLOWED})")

        b_abs = [a["metrics"].get("abstention_pass_rate") for a in b_runs]
        c_abs = [a["metrics"].get("abstention_pass_rate") for a in c_runs]
        if all(v is not None for v in b_abs + c_abs):
            abstention.append({"arm": name, "baseline": _spread(b_abs), "candidate": _spread(c_abs)})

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

    if not quality:
        raise CompareError("no quality measure is scored in every run of an arm they share")
    made_at = {side: [str(run.get("timestamp") or "") for run in runs] for side, runs in given.items()}
    latency = _latency(sides, made_at, arms, left_out)
    for row in latency["latency"]:
        for p in row.get("slower", ()):
            misses.append(
                f"{row['arm']} {p} latency: the candidate's lowest is {row['candidate'][p]['lowest']:.1f} ms, "
                f"{100 * (row['ratio'][p] - 1):.0f} % above the baseline's {row['baseline'][p]['lowest']:.1f} ms "
                f"({100 * latency['latency_allowed']:.0f} % is allowed{', with the spread of the runs' if latency['latency_limit'] else ''})")

    return {
        **{side: {"store": made[side]["memory_store"], "version": made[side]["version"],
                  "runs": [_label(run, i) for i, run in enumerate(runs)]} for side, runs in given.items()},
        "differences": differences,
        "corpus": _corpus(baseline[0]),
        "queries": len(_queries(baseline[0])),
        "ks": ks,
        "arms": arms,
        "left_out": left_out,
        "notes": notes,
        "quality": quality,
        "abstention": abstention,
        **latency,
        "by_category": by_category,
        "misses": misses,
        "gate": "MISS" if misses else "PASS",
    }


def _fmt(s: dict) -> str:
    return f"{s['mean']:.4f} [{s['lowest']:.4f}–{s['highest']:.4f}]"


def _runs(side: dict) -> str:
    n = len(side["runs"])
    return f"{n} run{'' if n == 1 else 's'}"


def _reservations(result: dict[str, Any]) -> str:
    """What the gate's verdict does not cover, for its own line."""
    said = []
    if result["latency_allowed"] is None:
        said.append("latency was not judged")
    elif result["latency_limit"]:
        said.append(f"slower was judged only above {100 * result['latency_allowed']:.0f} %")
    if result["left_out"]:
        said.append(f"{len(result['left_out'])} left out, named above")
    return f" ({'; '.join(said)})" if said else ""


def format_comparison(result: dict[str, Any]) -> list[str]:
    """The comparison as printable lines, ending with the ``GATE:`` line."""
    b, c = result["baseline"], result["candidate"]
    lines = [f"Recall comparison — baseline ({_runs(b)}) vs candidate ({_runs(c)})"]
    for d in result["differences"]:
        lines.append(f"  differs: {d['name']}: {d['baseline']} → {d['candidate']}"
                     + ("" if d["in_use"] else " (no compared arm took it from its run)"))
    if not result["differences"]:
        lines.append("  differs: nothing that the runs record; they do not record a change of code")
    lines += [
        f"  corpus {result['corpus']}, {result['queries']} queries",
        f"  arms {', '.join(result['arms'])}; k {', '.join(str(k) for k in result['ks'])}",
    ]
    for item in result["left_out"]:
        lines.append(f"  left out: {item}")
    lines += [f"  note: {note}" for note in result["notes"]]

    width = max(len(a) for a in result["arms"])
    lines += ["", f"Quality — mean [lowest–highest]; floor = baseline mean − baseline noise − {QUALITY_ALLOWED}"]
    for q in result["quality"]:
        lines.append(
            f"  {q['arm']:<{width}}  {q['metric']:<10}  baseline {_fmt(q['baseline'])}  "
            f"candidate {_fmt(q['candidate'])}  floor {q['floor']:.4f}  {q['verdict']}")
    if result["abstention"]:
        lines += ["", "Abstention on negative queries — reported, no verdict"]
        for a in result["abstention"]:
            lines.append(f"  {a['arm']:<{width}}  baseline {_fmt(a['baseline'])}  "
                         f"candidate {_fmt(a['candidate'])}")
    lines += ["", f"Latency — ms, lowest [highest] of each side's runs; {100 * LATENCY_ALLOWED:.0f} % slower is allowed"]
    if result["latency_limit"]:
        lines.append(f"  {'not judged' if result['latency_allowed'] is None else 'judged in part'}: {result['latency_limit']}")
    for lat in result["latency"]:
        for p in lat["ratio"]:
            lb, lc = lat["baseline"][p], lat["candidate"][p]
            verdict = ("  (waits for a language model)" if lat["waits"] else "  MISS" if p in lat.get("slower", ())
                       else "  PASS" if "verdict" in lat and not result["latency_limit"] else "")
            lines.append(
                f"  {lat['arm']:<{width}}  {p:<10}  baseline {lb['lowest']:.1f} [{lb['highest']:.1f}]  "
                f"candidate {lc['lowest']:.1f} [{lc['highest']:.1f}]  {100 * (lat['ratio'][p] - 1):+.0f} %{verdict}")
    lines += ["", "Per category — means, baseline → candidate, no verdict"]
    for arm, cats in result["by_category"].items():
        for cat, row in cats.items():
            parts = "  ".join(f"{m} {v['baseline']:.4f} → {v['candidate']:.4f}" for m, v in row.items())
            lines.append(f"  {arm:<{width}}  {cat:<10}  {parts}")
    lines += ["", f"GATE: {result['gate']}{_reservations(result)}"]
    lines += [f"  miss: {m}" for m in result["misses"]]
    return lines
