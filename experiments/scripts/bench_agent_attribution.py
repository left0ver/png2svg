"""Score the effective chain of verified revisions behind the published C.

This is an accounting of signed score changes in chronological order. It is
not a causal estimate for a different policy. Unselected branches contribute
nothing. The runner only reads a complete public experiment after inference.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from bench_agent import digest, score


def lineage(trace):
    parent = {
        row["step"]: row
        for row in trace["tools"]
        if row.get("verified") and row["step"] == row["active"]
    }
    target = trace["stages"]["C"]["revision"]
    order = []
    seen = set()
    while target != "A":
        if target in seen or target not in parent:
            raise ValueError("Broken revision ancestry")
        seen.add(target)
        row = parent[target]
        order.append(row)
        target = row["base"]
    return order[::-1]


def changes(root, tid, scores):
    work = root / "work" / tid
    trace = json.loads((root / "traces" / (tid + ".json")).read_text())
    values = {}
    for key in "ABC":
        path = work / (key + ".svg")
        row = scores[key][tid]
        if (
            row["sha256"] != digest(path)
            or row["sha256"] != trace["stages"][key]["sha256"]
        ):
            raise ValueError("Changed checkpoint for " + tid)
        values[row["sha256"]] = row
    baseline = scores["offline"][tid]["total"]
    current = scores["A"][tid]["total"]
    rows = [
        {
            "revision": "A",
            "action": "route",
            "total": current,
            "change": round(current - baseline, 2),
        }
    ]
    final = scores["A"][tid]["sha256"]
    for step in lineage(trace):
        name = step["step"]
        path = work / (name + ".svg")
        final = digest(path)
        if final not in values:
            values[final] = score(tid, path)
        if not values[final]["strict_valid"]:
            raise ValueError("Invalid intermediate revision")
        value = values[final]["total"]
        methods = {
            x["tool"]
            for x in step["tools"]
            if x.get("edits") or x.get("stats") or x.get("route")
        }
        act = "regions" if name == "B" else "+".join(sorted(methods))
        rows.append(
            {
                "revision": name,
                "parent": step["base"],
                "action": act,
                "total": value,
                "change": round(value - current, 2),
                "sha256": final,
            }
        )
        current = value
    if final != scores["C"][tid]["sha256"]:
        raise ValueError("Final trace does not reproduce published C")
    return rows


def selection_limits(scores, fit, regions):
    """Post-hoc diagnostic only. Never export a selector or a per-task recipe."""
    tasks = set(scores["C"])
    arms = {name: scores[name] for name in ("A", "B", "C", "offline", "full")}
    arms["all_fits"] = fit
    for name in ("opposite", "density"):
        arms[name] = {tid: row[name] for tid, row in regions.items()}
    if not tasks or any(set(v) != tasks for v in arms.values()):
        raise ValueError("Different evaluation sets")
    for tid in tasks:
        if fit[tid]["baseline_total"] != scores["offline"][tid]["total"]:
            raise ValueError("Mismatch in fit control")
        for key, stage in (("A", "A"), ("model", "B")):
            control, original = regions[tid][key], scores[stage][tid]
            if (control["sha256"], control["total"]) != (
                original["sha256"],
                original["total"],
            ):
                raise ValueError("Mismatch in region control")
        if not all(rows[tid]["strict_valid"] for rows in arms.values()):
            raise ValueError("Invalid candidate")
    # Use integer hundredths, the precision actually reported per drawing.
    cents = {k: {t: round(v[t]["total"] * 100) for t in tasks} for k, v in arms.items()}
    n = len(tasks)
    pools = []
    for size in (3, 5, 6, 8):
        names = list(cents)[:size]
        oracle = sum(max(cents[name][t] for name in names) for t in tasks)
        best = max(sum(cents[name].values()) for name in names)
        pools.append(
            {
                "arms": names,
                "best_single_mean": best / (100 * n),
                "best_per_drawing_mean": oracle / (100 * n),
                "room_from_selection": (oracle - best) / (100 * n),
            }
        )
    return pools


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fit", type=Path, help="Matched all-fits results.json")
    p.add_argument("--regions", type=Path, help="Matched region ablation results.json")
    args = p.parse_args()
    if bool(args.fit) != bool(args.regions):
        p.error("Supply --fit and --regions together")
    data = json.loads((args.run / "results.json").read_text())
    if not data["audit"]["pass"] or args.out.exists():
        p.error("Use an audited public run and a new output file")
    scores = data["results"]
    records = {t: changes(args.run, t, scores) for t in scores["C"]}
    signed = Counter()
    up = Counter()
    down = Counter()
    for rows in records.values():
        for row in rows:
            key = row["action"]
            v = round(row["change"] * 100)
            signed[key] += v
            up[key] += max(v, 0)
            down[key] += min(v, 0)
    n = len(records)
    summary = {
        k: {
            "mean_delta": v / (n * 100),
            "positive_sum": up[k] / 100,
            "negative_sum": down[k] / 100,
        }
        for k, v in signed.items()
    }
    if (
        abs(
            sum(signed.values()) / (n * 100)
            - (data["summary"]["C"]["total"] - data["summary"]["offline"]["total"])
        )
        > 0.00001
    ):
        raise ValueError("Attribution mismatch")
    output = {"summary": summary, "tasks": records}
    if args.fit:
        output["selection_limits"] = selection_limits(
            scores,
            json.loads(args.fit.read_text())["results"],
            json.loads(args.regions.read_text())["tasks"],
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(output, f, indent=2)
    print(summary)


if __name__ == "__main__":
    main()
