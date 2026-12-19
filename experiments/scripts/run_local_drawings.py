"""Two-pass drawing batch. Freeze and verify the CAD inputs before inference.

Preparation and replay never open a model connection. Only --deepseek transmits
verified public drawing previews and OCR snippets to the configured model service.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

KIT = Path(__file__).resolve().parents[1] / "png2svg_kit"
sys.path.insert(0, str(KIT))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(image, folder):
    names = (
        "raw.json",
        "baseline.svg",
        "primary/primitives.json",
        "primary/text_mask.png",
        "primary/ocr_texts.json",
        "primary/pipeline_v4_summary.json",
    )
    return {
        "source_sha256": sha(image),
        "files": {name: sha(folder / name) for name in names},
    }


def prepare(image, folder):
    from pipeline_v4 import run_pipeline_v4

    def capture(_gray, _texts, prims, _mask):
        (folder / "raw.json").write_text(json.dumps(prims, ensure_ascii=False))
        return "auto"

    result = run_pipeline_v4(
        image,
        folder / "baseline.svg",
        work_dir=folder / "primary",
        use_vlm=False,
        sem_ver="v4",
        vec_ver="v4",
        ocr_ver="v4",
        route_selector=capture,
        render_verify_images=False,
    )
    if not result.get("ok") or not result["verification"]["strict_valid"]:
        raise ValueError("Invalid baseline")
    (folder / "manifest.json").write_text(json.dumps(manifest(image, folder), indent=2))


def verify_source(image, folder):
    if json.loads((folder / "manifest.json").read_text()) != manifest(image, folder):
        raise ValueError(f"Changed image or baseline for {image}")


def verify_public(dataset, images):
    """Real model batches accept only intact inputs from the public example set."""
    import bench_v4

    if (
        dataset.resolve() != bench_v4.DATASET.resolve()
        or [path.parent.parent.name for path in images] != list(bench_v4.ALL_TASKS)
        or not bench_v4.run_integrity_and_leakage_audit()["pass"]
    ):
        raise ValueError("Expected the original, verified public dataset")


def verify_public_image(image):
    """Keep the one-image experiment subject to the same opt-in as batch runs."""
    import bench_v4

    images = sorted(bench_v4.DATASET.glob("*/input/drawing.png"))
    if image.resolve() not in {p.resolve() for p in images}:
        raise ValueError("External requests are limited to verified public drawings")
    verify_public(bench_v4.DATASET, images)


def process(args, image):
    name = image.parent.parent.name
    prepared = args.prepared / name
    if args.prepare:
        if prepared.is_dir():
            verify_source(image, prepared)
            return "verified"
        args.prepared.mkdir(parents=True, exist_ok=True)
        # Each OCR process releases the GPU at the end of one sheet.
        with tempfile.TemporaryDirectory(dir=args.prepared, prefix=".building-") as tmp:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                str(args.dataset),
                "--prepare",
                "--prepared",
                str(args.prepared),
                "--single",
                name,
                "--staging",
                tmp,
            ]
            proc = subprocess.run(
                cmd, capture_output=True, env=os.environ.copy(), check=False
            )
            if proc.returncode:
                raise RuntimeError(proc.stderr.decode(errors="replace")[-1500:])
            Path(tmp).rename(prepared)
        return "prepared"
    from agent_focus import execute
    from agent_planner import Planner

    verify_source(image, prepared)
    base = args.out / "work" / name
    target = args.out / "svgs" / (name + ".svg")
    if (base / "trace.json").exists():
        tr = json.loads((base / "trace.json").read_text())
        if (
            tr["source_sha256"] != sha(image)
            or tr["policy"] != ("purpose" if args.purpose else "focused")
            or sha(target) != tr["stages"]["C"]["sha256"]
            or tr["live"] != args.deepseek
            or tr["preparation"] != sha(prepared / "manifest.json")
            or tr["implementation"] != code_hash()
        ):
            raise ValueError("Stale result; choose a new output directory")
        if args.replay:
            prior = json.loads((args.replay / "work" / name / "trace.json").read_text())
            if prior["calls"] != tr["calls"] or prior["stages"] != tr["stages"]:
                raise ValueError("Different replay trace")
        elif tr["model"] != args.client.config.model:
            raise ValueError("Model changed")
        return "verified"
    if base.exists() or target.exists():
        raise ValueError(f"Incomplete task {name}. Use a new output directory.")
    original = None
    if args.replay:
        original = json.loads((args.replay / "work" / name / "trace.json").read_text())
        if original["source_sha256"] != sha(image) or original["preparation"] != sha(
            prepared / "manifest.json"
        ):
            raise ValueError("Changed replay inputs")
        planner = Planner(None, 2, original["calls"])
        model = original["model"]
    else:
        planner = Planner(args.client, 2)
        model = args.client.config.model
    base.parent.mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base.parent, prefix=".working-") as tmp:
        stage = Path(tmp)
        result = execute(image, prepared, stage, planner, purpose=args.purpose)
        if original and any(
            original[k] != result[k]
            for k in ("policy", "calls", "stages", "tools", "accepted", "requested")
        ):
            raise ValueError("Different replay SVG")
        result.update(
            preparation=sha(prepared / "manifest.json"),
            implementation=code_hash(),
            model=model,
        )
        (stage / "trace.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False)
        )
        with target.open("xb") as f:
            f.write((stage / "C.svg").read_bytes())
        stage.rename(base)
    return f"calls={len(planner.calls)} requests={result['requested']} accepted={result['accepted']} fallback={result['fallback']}"


def code_hash():
    return {p.name: sha(p) for p in [*sorted(KIT.glob("*.py")), Path(__file__)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--purpose",
        action="store_true",
        help="Require functional evidence for repeated objects",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument(
        "--deepseek",
        action="store_true",
        help="Send only verified public previews, crops and selected OCR to DeepSeek",
    )
    group.add_argument("--replay", type=Path)
    parser.add_argument("--single", help="Restrict batch to one directory name")
    parser.add_argument("--staging", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.prepare and not args.out:
        parser.error("Provide --out for decisions or replay")
    if args.prepare and args.purpose:
        parser.error("--purpose applies to decisions or replay only")
    images = sorted(args.dataset.glob("*/input/drawing.png"))
    if args.deepseek:
        try:
            verify_public(args.dataset, images)
        except ValueError as exc:
            parser.error(str(exc))
    if args.single:
        images = [p for p in images if p.parent.parent.name == args.single]
    if not images:
        parser.error("No input drawings")
    if args.staging:
        if not args.prepare or len(images) != 1 or any(args.staging.iterdir()):
            parser.error("Unexpected staging path")
        prepare(images[0], args.staging)
        return
    if args.deepseek:
        from agent_planner import deepseek_client

        for image in images:
            verify_source(image, args.prepared / image.parent.parent.name)
        args.client = deepseek_client()
    for img in images:
        print(img.parent.parent.name, process(args, img), flush=True)


if __name__ == "__main__":
    main()
