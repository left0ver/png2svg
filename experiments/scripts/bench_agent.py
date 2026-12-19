"""Generate once, score every prefix independently. The solver never sees scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import bench_v4 as v4

STAGES = ("A", "B", "C")
METRICS = ("total", "prim", "sem", "rend", "text")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {p.name: digest(p) for p in sorted(v4.KIT_DIR.glob("*.py"))}


def generate(root, tid, args):
    folder = root / "work" / tid
    trace = folder / "trace.json"
    image = v4.DATASET / tid / "input" / "drawing.png"
    if not trace.is_file():
        if folder.exists() and any(folder.iterdir()):
            raise RuntimeError(
                f"Incomplete task in {folder}. Move this folder before retrying."
            )
        cmd = [
            str(v4.TOOLS_PY),
            str(v4.KIT_DIR / "pipeline_agent.py"),
            str(image),
            str(root / "svgs" / f"{tid}.svg"),
            "--work-dir",
            str(folder),
            "--max-calls",
            str(args.max_calls),
        ]
        if args.replay:
            cmd.extend(["--replay", str(args.replay / "traces" / f"{tid}.json")])
        else:
            cmd.append("--live")
        env = v4.build_tools_env()
        proc = subprocess.run(cmd, check=False, env=env, text=True, capture_output=True)
        if proc.returncode:
            raise RuntimeError(f"Task {tid} failed: {proc.stderr[-1200:]}")
    data = json.loads(trace.read_text())
    if data["source_sha256"] != digest(image) or data["live"] != args.live:
        raise ValueError(f"Stale trace for {tid}")
    if data["mode"] != "agent" or data["max_calls"] != args.max_calls:
        raise ValueError(f"Mismatched replay mode or budget for {tid}")
    if args.replay:
        wanted = json.loads((args.replay / "traces" / f"{tid}.json").read_text())
        if data["calls"] != wanted["calls"] or any(
            wanted["stages"][stage]["sha256"] != data["stages"][stage]["sha256"]
            for stage in STAGES
        ):
            raise ValueError(f"Replay mismatch for {tid}")
    for stage in STAGES:
        if digest(folder / (stage + ".svg")) != data["stages"][stage]["sha256"]:
            raise ValueError(f"Changed checkpoint: {tid} {stage}")
    if digest(root / "svgs" / (tid + ".svg")) != data["stages"]["C"]["sha256"]:
        raise ValueError(f"Final SVG mismatch for {tid}")
    saved = {
        k: data[k]
        for k in (
            "mode",
            "source_sha256",
            "model",
            "max_calls",
            "calls",
            "tools",
            "stages",
            "automatic_solver",
            "fallback",
        )
    }
    (root / "traces" / (tid + ".json")).write_text(
        json.dumps(saved, ensure_ascii=False, indent=2)
    )
    print(
        f"{tid} {data['automatic_solver']} -> {data['stages']['A']['solver']} "
        f"{len(data['calls'])} decisions, revision {data['revision']}, fallback={data['fallback']}",
        flush=True,
    )
    return data


def score(tid, path):
    result = v4.score_svg_official(tid, path)
    if not result["ok"]:
        raise RuntimeError(
            f"Official scorer failed on {path}: {result.get('stderr', '')[-300:]}"
        )
    return {
        **{k: result[k] for k in (*METRICS, "strict_valid", "format_warnings_count")},
        "fp": result["sem_detail"]["fp_cls"],
        "classes": {c["name"]: c["f1"] for c in result["sem_detail"]["per_class"]},
    }


def controls(path, tasks, mode):
    d = json.loads(path.read_text())
    if isinstance(d.get("results"), dict) and mode in d["results"]:
        # Reuse the exact control measurements bundled in a replay instead
        # of silently substituting a different run of the same model.
        rows = d["results"][mode]
        return {tid: rows[tid] for tid in tasks}
    if d["mode"] != mode:
        raise ValueError(f"Wrong control file: {path}")
    records = {row["tid"]: row for row in d["results"]}
    out = {}
    for tid in tasks:
        row = records[tid]
        s, run = row["score"], row["run"]
        if not s.get("ok") or not run.get("ok"):
            raise ValueError(f"Missing control: {mode} {tid}")
        tel = run["telemetry"].get("vlm_telemetry") or {}
        out[tid] = {
            **{k: s[k] for k in (*METRICS, "strict_valid", "format_warnings_count")},
            "fp": s["sem_detail"]["fp_cls"],
            "classes": {c["name"]: c["f1"] for c in s["sem_detail"]["per_class"]},
            "cost_usd": run["cost_usd"],
            "seconds": run["dt"],
            "requests": tel.get("total_calls", 0) + tel.get("retries", 0),
            "model": tel.get("config", {}).get("model"),
            "errors": tel.get("errors", 0)
            + int(bool(run["telemetry"].get("vlm_error"))),
        }
    return out


def aggregate(rows):
    return {
        **{
            k: round(statistics.mean(r[k] for r in rows.values()), 6)
            for k in (*METRICS, "seconds", "cost_usd")
        },
        "minimum": min(r["total"] for r in rows.values()),
        "valid": sum(r["strict_valid"] for r in rows.values()),
        "fp": sum(len(r["fp"]) for r in rows.values()),
        "requests": sum(r["requests"] for r in rows.values()),
    }


def report(root, results, plans, audit, manifest):
    means = {name: aggregate(rows) for name, rows in results.items()}
    issues = [tid for tid, p in plans.items() if p["fallback"]]
    data = {
        "manifest": manifest,
        "audit": audit,
        "summary": means,
        "incomplete_model_calls": issues,
        "results": results,
    }
    (root / "results.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
    keys = list(results)
    lines = [
        "# 公开样题分阶段评测",
        "",
        f"{len(plans)} 题，使用官方原生评分器。A 选择全图算法，B 追加区域工具，C 再根据反馈迭代。三阶段共享同一条执行轨迹。",
        "",
        "| 配置 | 总分 | 最低 | 图元 | 语义 | 渲染 | 文字 | 合规 | 误报类 | 秒/图 | 请求总数 | 估算美元/图 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, vals in means.items():
        lines.append(
            f"| {name} | "
            + " | ".join(
                f"{vals[k]:.2f}"
                for k in ("total", "minimum", "prim", "sem", "rend", "text")
            )
            + f" | {vals['valid']} | {vals['fp']} | {vals['seconds']:.1f} | {vals['requests']} | {vals['cost_usd']:.6f} |"
        )
    lines += [
        "",
        "Agent 耗时为从程序开始重建到对应检查点的累计时间。对照耗时包含 Python 子进程启动。费用根据本地配置估算。",
        "",
        "| 题目 | " + " | ".join(keys) + " | C 相比 Offline | C 相比 Full | 最终版本 |",
        "|---|" + "---:|" * (len(keys) + 2) + "---|",
    ]
    for t, p in plans.items():
        vals = {k: results[k][t]["total"] for k in keys}
        lines.append(
            f"| [{t}](traces/{t}.json) | "
            + " | ".join(f"{v:.2f}" for v in vals.values())
            + f" | {vals['C'] - vals['offline']:+.2f} | {vals['C'] - vals['full']:+.2f} | {p['revision']} |"
        )
    lines += [
        "",
        f"模型请求失败后保留已验证结果的题目为 {', '.join(issues) or '无'}。",
        f"数据完整性和代码审计{'通过' if audit['pass'] else '未通过'}。",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:11]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tasks", default=",".join(v4.ALL_TASKS))
    parser.add_argument("--offline", type=Path)
    parser.add_argument("--full", type=Path)
    parser.add_argument("--max-calls", type=int, choices=range(3, 7), default=5)
    parser.add_argument("--workers", type=int, default=2)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--live", action="store_true", help="Call the configured VLM on public drawings"
    )
    group.add_argument(
        "--replay", type=Path, help="Offline replay of a previous benchmark directory"
    )
    args = parser.parse_args()
    for mode in ("offline", "full"):
        if getattr(args, mode) is None:
            folder = args.replay or v4.RESULTS_ROOT / ("v55_" + mode)
            setattr(args, mode, folder / "results.json")
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.out.resolve()
    tasks = args.tasks.split(",")
    if len(set(tasks)) != len(tasks) or not set(tasks) <= set(v4.ALL_TASKS):
        parser.error("Specify unique public task IDs")
    audit = v4.run_integrity_and_leakage_audit()
    if not audit["pass"]:
        sys.exit("Dataset integrity or inference code audit failed")
    results = {m: controls(getattr(args, m), tasks, m) for m in ("offline", "full")}
    models = {c["model"] for c in results["full"].values()}
    manifest = {
        "python_sources": sources(),
        "benchmark": digest(Path(__file__)),
        "controls": {m: digest(getattr(args, m)) for m in ("offline", "full")},
        "tasks": tasks,
        "live": args.live,
        "max_calls": args.max_calls,
        "replay": {t: digest(args.replay / "traces" / (t + ".json")) for t in tasks}
        if args.replay
        else None,
    }
    stamp = root / "manifest.json"
    if not stamp.exists() and root.exists() and any(root.iterdir()):
        parser.error("Existing directory has no manifest. Choose an empty --out")
    if stamp.is_file() and json.loads(stamp.read_text()) != manifest:
        parser.error("Inputs, options or code changed; choose a fresh --out")
    for name in ("svgs", "work", "traces"):
        (root / name).mkdir(exist_ok=True, parents=True)
    stamp.write_text(json.dumps(manifest, indent=2))
    plans = {}
    for tid in tasks:
        if sources() != manifest["python_sources"]:
            raise RuntimeError("Solver sources changed while benchmarking")
        plans[tid] = generate(root, tid, args)
        if models != {plans[tid]["model"]}:
            raise ValueError("Mismatched control and agent models")
    # Keep all scoring outside the decision loop. Identical bytes for the same task share a score.
    futures = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for stage in STAGES:
            for tid, plan in plans.items():
                key = (tid, plan["stages"][stage]["sha256"])
                if key not in futures:
                    futures[key] = ex.submit(
                        score, tid, root / "work" / tid / (stage + ".svg")
                    )
        for stage in STAGES:
            results[stage] = {}
            for tid, plan in plans.items():
                state = plan["stages"][stage]
                s = futures[tid, state["sha256"]].result()
                results[stage][tid] = {**state, **s}
    if (
        sources() != manifest["python_sources"]
        or digest(Path(__file__)) != manifest["benchmark"]
    ):
        raise RuntimeError("Implementation changed during the benchmark")
    audit = v4.run_integrity_and_leakage_audit()
    report(root, results, plans, audit, manifest)
    if not audit["pass"]:
        raise RuntimeError("Final integrity audit failed")


if __name__ == "__main__":
    main()
