"""Validate flat compiler output and build a local preliminary ZIP. Never uploads."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCORER = ROOT / "AI4E-2026-public-png2svg/001/selftest/scorer"
NAMES = tuple(f"{i:03d}.svg" for i in range(1, 21))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def inspect_svg(scorer, dataset, name, payload):
    folder = dataset / Path(name).stem
    drawing = (folder / "input/drawing.png").read_bytes()
    width, height = struct.unpack(">II", drawing[16:24])
    instruction = (folder / "instruction.md").read_text(encoding="utf-8")
    allowed = set(re.findall(r"\| `([a-z_]+)` \|", instruction)) | {"annotation"}
    if len(allowed) != 31:
        raise ValueError(f"{name}: missing or inconsistent class definition")
    raw = payload.decode("utf-8")
    root = ET.fromstring(raw)
    scorer.CONFIG = scorer.TaskConfig(folder.name, "preliminary", width, height, ())
    issues = scorer.check_svg_strict(root, raw)
    if issues:
        raise ValueError(f"{name}: {issues[:3]}")
    scorer.resolve_stylesheets(root)
    excluded = scorer.remove_unsupported_geometry(root)
    invisible = scorer.check_visibility(root)[1]
    if invisible or excluded:
        raise ValueError(f"{name}: invisible or unsupported elements")
    counts = Counter()
    labels = Counter()
    for element in root:
        kind = scorer.local_name(element.tag)
        if kind not in {"line", "path", "circle", "text"} or len(element):
            raise ValueError(f"{name}: unsupported compiler output {kind}")
        counts[kind] += 1
        if "data-semantic-name" in element.attrib:
            label = element.get("data-semantic-name")
            if label not in allowed:
                raise ValueError(f"{name}: illegal class {label}")
            labels[label] += 1
        if kind == "path":
            failures = []
            parsed = scorer.path_to_prims(element.get("d"), 100, failures)
            if len(parsed) != 1 or failures:
                raise ValueError(f"{name}: invalid arc data")
    if not counts["line"] or not counts["text"]:
        raise ValueError(f"{name}: empty geometry or text")
    return {
        "file": name,
        "width": width,
        "height": height,
        "counts": counts,
        "labels": labels,
        "source_sha256": digest(drawing),
        "sha256": digest(payload),
    }


def package(dataset, svgs, output, traces=None, *, control=None):
    if traces and control:
        raise ValueError("Choose a single provenance source")
    checks = None
    if control:
        checks = json.loads(control.read_text())["tasks"]
        if sorted(checks) != [Path(name).stem for name in NAMES]:
            raise ValueError("Incomplete local run")
    if (
        output.suffix.lower() != ".zip"
        or output.exists()
        or output.with_suffix(".json").exists()
    ):
        raise ValueError("Choose a new .zip output and report path")
    actual = sorted(
        p.name for p in svgs.iterdir() if p.is_file() and p.suffix.lower() == ".svg"
    )
    if actual != list(NAMES):
        raise ValueError("Expected exactly the preliminary SVG file names")
    sys.path.insert(0, str(SCORER))
    import svg_scorer_core as scorer

    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name in NAMES:
            info = zipfile.ZipInfo(name)
            archive.writestr(
                info,
                (svgs / name).read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=8,
            )
    if stream.tell() >= 100_000_000:
        raise ValueError("Archive exceeds the upload size limit")
    with zipfile.ZipFile(stream) as archive:
        if archive.namelist() != list(NAMES) or archive.testzip() is not None:
            raise ValueError("Invalid ZIP structure or checksum")
        records = []
        for name in NAMES:
            row = inspect_svg(scorer, dataset, name, archive.read(name))
            if checks is not None:
                local = checks[Path(name).stem]
                if (
                    local["source_sha256"] != row["source_sha256"]
                    or local["output"] != row["sha256"]
                ):
                    raise ValueError(
                        f"Source or output does not match local run: {name}"
                    )
            if traces:
                trace = json.loads(
                    (traces / Path(name).stem / "trace.json").read_text()
                )
                if (
                    trace["source_sha256"] != row["source_sha256"]
                    or trace["stages"]["C"]["sha256"] != row["sha256"]
                ):
                    raise ValueError(
                        f"Source or output does not match the run trace: {name}"
                    )
            records.append(row)
    blob = stream.getvalue()
    report = {"zip_sha256": digest(blob), "zip_bytes": len(blob), "files": records}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        f.write(blob)
    with output.with_suffix(".json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Extracted preliminary drawings")
    parser.add_argument("svgs", type=Path)
    parser.add_argument("output", type=Path)
    provenance = parser.add_mutually_exclusive_group()
    provenance.add_argument(
        "--control", type=Path, help="Verify the offline tool batch results.json"
    )
    provenance.add_argument(
        "--traces",
        type=Path,
        help="Require agent work/<id>/trace.json hashes for every drawing",
    )
    args = parser.parse_args()
    report = package(
        args.dataset, args.svgs, args.output, args.traces, control=args.control
    )
    print(
        f"{len(report['files'])} SVG files verified, {report['zip_bytes']} bytes, SHA256 {report['zip_sha256']}"
    )


if __name__ == "__main__":
    main()
