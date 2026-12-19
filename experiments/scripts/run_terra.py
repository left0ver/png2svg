"""Run a single drawing with the Sandbase Terra client or replay saved responses.

Live mode sends derived CAD previews, local crops and OCR cues for this drawing.
Only the named model can supply decisions. The output directory holds private
model responses, and only the verified SVG belongs in the submission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from run_local_drawings import KIT, sha

sys.path.insert(0, str(KIT))
from agent_focus import execute
from agent_ownership import classify, residuals, transfer
from agent_planner import Planner, compact
from pipeline_v4 import run_pipeline_v4
from vlm_reviewer import VLMClient, VLMConfig

MODEL = "openai/gpt-6.1-terra"
URL = "https://api.sandbase.ai/v1"


def write_json(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


class TerraClient(VLMClient):
    """Reuse only successful responses to identical prompts and identical pixels."""

    def __init__(self, root, cache, live):
        key = os.environ.pop("PNG2SVG_VLM_API_KEY", "").strip() if live else "offline"
        if not key:
            raise ValueError("Set PNG2SVG_VLM_API_KEY for this run")
        super().__init__(
            VLMConfig(
                URL,
                key,
                MODEL,
                timeout_sec=125,
                max_workers=4,
                max_tokens=8192,
                thinking_mode="auto",
            )
        )
        self.root = root.resolve()
        self.cache = cache
        self.live = live
        self.calls = []
        self.cache.mkdir(parents=True, exist_ok=True)
        self.failed = False

    def call_json(
        self, *, task_name, system_prompt, user_text, image_paths, max_retries=2
    ):
        images = [p.resolve() for p in image_paths]
        if not images or any(
            not p.is_relative_to(self.root) or p.suffix != ".png" or not p.is_file()
            for p in images
        ):
            raise ValueError("Expected generated previews in this drawing's workspace")
        request = [
            URL,
            MODEL,
            "low",
            self.config.max_tokens,
            task_name,
            system_prompt,
            user_text,
            [sha(p) for p in images],
        ]
        digest = hashlib.sha256(compact(request).encode()).hexdigest()
        path = self.cache / (digest + ".json")
        hit = path.exists()
        if hit:
            entry = json.loads(path.read_text())
            answer, stats = entry["answer"], entry["stats"]
            if digest != entry["sha256"] or stats.get("task") != task_name:
                raise ValueError("Invalid response cache")
        else:
            if not self.live or self.failed:
                self.failed = True
                raise RuntimeError(f"No saved reply for {task_name}")
            answer, stats = super().call_json(
                task_name=task_name,
                system_prompt=system_prompt,
                user_text=user_text,
                image_paths=images,
                max_retries=max_retries,
            )
        self.calls.append(dict(stats, sha256=digest, reused=hit))
        print(
            task_name,
            "cache" if hit else "live",
            stats["ok"],
            stats["latency_sec"],
            stats["retries"],
            stats.get("error"),
            flush=True,
        )
        if (
            not stats["ok"]
            or stats.get("response_model") != MODEL
            or not isinstance(answer, dict)
        ):
            self.failed = True
            raise RuntimeError(f"Unverified model response for {task_name}")
        if not hit:
            write_json(path, {"sha256": digest, "stats": stats, "answer": answer})
        return answer, stats


def run(image, out, replay=None):
    tid = image.parent.parent.name
    folder = out / "work" / tid
    dest = out / "svgs" / (tid + ".svg")
    source = sha(image)
    trace = folder / "trace.json"
    if trace.exists():
        saved = json.loads(trace.read_text())
        if (
            saved["source_sha256"] != source
            or saved["model"] != MODEL
            or saved["stages"]["C"]["sha256"] != sha(dest)
        ):
            raise ValueError("Different existing result")
        print(tid, "verified existing result")
        return
    folder.mkdir(parents=True, exist_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    client = TerraClient(folder, (replay or out) / "responses" / tid, replay is None)
    route_planner = Planner(client, 1)
    ownership = Planner(client, 6)
    focus = Planner(client, 1)
    role_info = {}

    def select(gray, texts, prims, _mask):
        write_json(folder / "raw.json", prims)
        route = route_planner.route(gray, texts, folder / "route.png")
        if route_planner.failed:
            raise RuntimeError("No valid high-level route response")
        print("route selected", route, flush=True)
        return route

    def assign(gray, prims, props):
        groups = residuals(gray.shape, prims, props)
        roles = classify(gray, prims, groups, ownership, folder, relations=True)
        if ownership.failed:
            raise RuntimeError("Ownership planner failed")
        changes = transfer(prims, groups, roles, "model")
        role_info.update(
            groups=[len(g.ids) for g in groups],
            roles=roles,
            changed=sum(len(c.labels) for c in changes),
        )
        return [*props, *changes]

    primary = folder / "primary"
    result = run_pipeline_v4(
        image,
        folder / "baseline.svg",
        work_dir=primary,
        use_vlm=True,
        ocr_ver="v4",
        vec_ver="v4",
        sem_ver="v4",
        pass2_mode="auto",
        vlm_client=client,
        render_verify_images=False,
        route_selector=select,
        lift_role_selector=assign,
    )
    telemetry = result.get("vlm_telemetry") or {}
    errors = [
        result.get("vlm_error"),
        (result.get("pass2") or {}).get("error"),
        (result.get("block_stats") or {}).get("error"),
    ]
    if (
        not result.get("ok")
        or not result["verification"]["strict_valid"]
        or any(errors)
        or client.failed
        or not telemetry.get("num_calls")
        or telemetry["errors"]
        or not all(
            t.get("response_model") == MODEL and t.get("ok")
            for t in telemetry["call_details"]
        )
    ):
        raise RuntimeError("Unverified full pipeline, see private run summary")
    reviewed = folder / "review"
    reviewed.mkdir(exist_ok=True)
    record = execute(image, folder, reviewed, focus, purpose=True, review_all=True)
    if (
        focus.failed
        or client.failed
        or not record["stages"]["C"]["strict_valid"]
        or source != sha(image)
        or not client.calls
    ):
        raise RuntimeError("Review or source verification failed")
    shutil.copyfile(reviewed / "C.svg", dest)
    record.update(
        model=MODEL,
        live=client.live,
        route=route_planner.calls,
        ownership=ownership.calls,
        roles=role_info,
        telemetry=client.calls,
    )
    if sha(dest) != record["stages"]["C"]["sha256"]:
        raise RuntimeError("Incomplete output copy")
    write_json(trace, record)
    print(tid, "done", len(client.calls), "calls", record["accepted"], role_info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--send-previews-to-sandbase",
        action="store_true",
        help="Allow this drawing's derived previews and OCR to go to Sandbase",
    )
    mode.add_argument(
        "--replay", type=Path, help="No network. Read responses from this run"
    )
    args = parser.parse_args()
    os.umask(0o077)
    run(args.image, args.out, args.replay)
