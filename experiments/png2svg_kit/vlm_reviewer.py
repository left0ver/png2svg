"""Fixed-Budget Parallel VLM Auditor for PNG2SVG v4.

Architecture ("Heavy Offline Engine + Fast Parallel VLM Auditor"):
- ZERO free-form bash, ZERO agent loops, ZERO timeouts.
- Pass 1 fires concurrent OpenAI-compatible multimodal calls via ThreadPoolExecutor:
  (a) Global Semantic Gatekeeper: original drawing + init_semantics.png + class summary + OCR keywords
      -> drops false-positive classes (protects Macro F1), fixes class swaps, reports expected classes.
  (b) 1-4 Parallel Contact-Sheet Cluster Auditors: side-by-side (Context | Red-Highlighted Cluster)
      6-cell sheets for top uncertain/unlabeled compact clusters -> strict JSON cluster labels.
  (c) OCR Low-Confidence Auditor: reviews ocr_review.png montage -> strict JSON delete/update edits.
- Pass 2 (optional, triggered only on critical warnings or explicit request):
  1-shot post-compile check on verify_semantics.png to catch any residual FP class.

Credentials are loaded dynamically at runtime from env vars:
  PNG2SVG_VLM_API_KEY, PNG2SVG_VLM_BASE_URL, PNG2SVG_VLM_MODEL
configured via standard environment variables. Secrets are never logged.
"""

from __future__ import annotations

import base64
import collections
import concurrent.futures
import dataclasses
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests

from svg_compiler_v4 import (
    TARGET_SEMANTICS,
    VALID_SEMANTICS,
    render_cluster_contact_sheets,
    render_hunt_region_image,
    render_original_with_grid,
    render_semantic_overview,
)

# General Chinese architectural & structural CAD domain tables (100% task-agnostic)
ARCH_ONLY_CLASSES: set[str] = {
    "bed",
    "sofa",
    "bathtub",
    "toilet",
    "squat_toilet",
    "urinal",
    "sink",
    "other_plumbing_fixture",
    "table",
    "chair",
    "fire_hydrant",
    "parking_space",
    "single_leaf_door",
    "double_leaf_door",
    "unequal_leaf_double_door",
    "other_door",
}
STRUCT_ONLY_CLASSES: set[str] = {
    "rebar",
    "foundation",
    "pile",
    "steel_beam",
    "steel_column",
    "concrete_beam",
}
FIXTURE_AND_FURNITURE_CLASSES: set[str] = {
    "toilet",
    "squat_toilet",
    "sink",
    "urinal",
    "bathtub",
    "other_plumbing_fixture",
    "bed",
    "sofa",
    "chair",
    "table",
}
ENVELOPE_AND_STRUCT_CLASSES: set[str] = {
    "wall",
    "glass",
    "grid",
    "stairs",
    "elevator",
    "concrete_beam",
    "concrete_column",
    "steel_beam",
    "steel_column",
    "foundation",
    "pile",
    "rebar",
}
CORE_NO_HUNT_OVERWRITE: set[str] = {
    "single_leaf_door",
    "double_leaf_door",
    "unequal_leaf_double_door",
    "other_door",
    "elevator",
    "stairs",
    "grid",
    "concrete_column",
    "concrete_beam",
    "steel_beam",
    "steel_column",
    "foundation",
    "pile",
    "bed",
    "toilet",
    "squat_toilet",
    "bathtub",
    "glass",
}
HUNT_WALL_OVERRIDE_CLASSES: set[str] = {
    "sofa",
    "table",
    "chair",
    "other_plumbing_fixture",
    "opening",
    "sink",
    "urinal",
    "fire_hydrant",
}
PROPAGATABLE_CLASSES: set[str] = {
    "opening",
    "concrete_column",
    "steel_column",
    "urinal",
    "sink",
    "toilet",
    "squat_toilet",
    "bathtub",
    "chair",
    "sofa",
    "table",
    "other_plumbing_fixture",
    "single_leaf_door",
    "double_leaf_door",
}

# High-specificity Chinese CAD OCR patterns corroborating missing semantic classes
OCR_CORROBORATION_PATTERNS: dict[str, re.Pattern[str]] = {
    "opening": re.compile(r"(管井|管道井|风井|电井|强电井|弱电井|弱电|水井|暖井|排烟井|烟道|预留孔|留洞|洞口|板洞|采光井|井道|空调井)"),
    "steel_column": re.compile(r"(钢柱|型钢柱|劲性柱|SRC柱|GKZ|XZGKZ|STZ|GGZ)", re.I),
    "fire_hydrant": re.compile(r"(消火栓|消防栓|XHS)", re.I),
    "sofa": re.compile(r"(休息|客厅|接待|贵宾|按摩|会客|起居|候车|茶室|大堂)"),
    "table": re.compile(r"(会议|服务台|前台|值班室|办公室|阅览|书房|教室|餐厅|标准间|客房)"),
    "chair": re.compile(r"(会议|办公|阅览|书房|教室|餐厅|标准间|客房|贵宾)"),
    "other_plumbing_fixture": re.compile(r"(淋浴|桑拿|洗浴|浴室|拖布|开水|消毒间|消毒|冷水|热水|温水|洗衣|洁具)"),
    "urinal": re.compile(r"(男厕|卫生间|卫厕|洗手间|公厕)"),
    "sink": re.compile(r"(男厕|女厕|卫生间|卫厕|洗手间|盥洗|茶水|厨房|标准间|客房|浴室)"),
    "toilet": re.compile(r"(卫生间|卫厕|洗手间|标准间|客房|套房|浴室)"),
    "squat_toilet": re.compile(r"(男厕|女厕|卫生间|卫厕|公厕)"),
    "bathtub": re.compile(r"(浴室|洗浴|标准间|客房|套房|卫生间)"),
    "rebar": re.compile(r"([ABCΦ]\s*\d{1,2}\s*@\s*\d{2,3}|配筋|底筋|面筋|负筋|板筋|箍筋|每边.{0,3}肢|%%13[012])", re.I),
}

# Keyword-triggered Targeted Room/Zone Hunting rules (fires ONLY when candidate classes are missing/low)
HUNT_ZONE_SPECS: list[dict[str, Any]] = [
    {
        "zone_type": "lounge_furniture",
        "drawing_types": {"architectural"},
        "regex": re.compile(r"(休息|客厅|接待|贵宾|按摩|会客|起居|候车|茶室|大堂)"),
        "candidates": [("sofa", 20), ("table", 15), ("chair", 15)],
        "min_local_compact": 4,
        "pad": 300,
    },
    {
        "zone_type": "desk_conference",
        "drawing_types": {"architectural"},
        "regex": re.compile(r"(会议|服务台|前台|值班室|阅览|书房|教室|餐厅)"),
        "candidates": [("table", 15), ("sofa", 20), ("chair", 15)],
        "min_local_compact": 5,
        "pad": 320,
    },
    {
        "zone_type": "wet_plumbing",
        "drawing_types": {"architectural"},
        "regex": re.compile(r"(淋浴|桑拿|洗浴|浴室|拖布|开水|消毒间|消毒|冷水|热水|温水|洗衣|洁具)"),
        "candidates": [("other_plumbing_fixture", 45), ("sink", 15), ("bathtub", 10)],
        "min_local_compact": 4,
        "pad": 210,
    },
    {
        "zone_type": "restroom_missing",
        "drawing_types": {"architectural"},
        "regex": re.compile(r"(男厕|女厕|卫生间|卫厕|洗手间|盥洗)"),
        "candidates": [("urinal", 10), ("other_plumbing_fixture", 15), ("sink", 15), ("squat_toilet", 10), ("toilet", 10)],
        "min_local_compact": 8,
        "pad": 190,
    },
    {
        "zone_type": "shaft_opening",
        "drawing_types": {"architectural", "structural"},
        "regex": re.compile(r"(管井|管道井|风井|电井|强电井|弱电井|弱电|水井|暖井|排烟井|烟道|预留孔|留洞|洞口|板洞|采光井|井道|空调井)"),
        "candidates": [("opening", 15)],
        "min_local_compact": 2,
        "pad": 170,
    },
    {
        "zone_type": "fire_hydrant",
        "drawing_types": {"architectural"},
        "regex": re.compile(r"(消火栓|消防栓|XHS)", re.I),
        "candidates": [("fire_hydrant", 1)],
        "min_local_compact": 2,
        "pad": 150,
    },
    {
        "zone_type": "steel_column",
        "drawing_types": {"structural"},
        "regex": re.compile(r"(钢柱|型钢柱|劲性柱|SRC柱|GKZ|XZGKZ|STZ|GGZ)", re.I),
        "candidates": [("steel_column", 3)],
        "min_local_compact": 3,
        "pad": 180,
    },
]

# Concise competition class guide included in VLM system prompts (exact categories.json semantics)
CLASS_GUIDE_COMPACT = """Valid 30 competition component classes (+ 'annotation' for non-component CAD markup):
- grid: axis/grid lines aligned with numbered axis bubbles (NEVER walls or dimension lines)
- single_leaf_door: single swing door (1 arc + 1 leaf line)
- double_leaf_door: symmetric double swing door (2 equal arcs + 2 leaves)
- unequal_leaf_double_door: unequal double swing door (1 wide + 1 narrow arc/leaf)
- other_door: sliding/rolling/revolving/civil-defense door
- elevator: rectangular elevator shaft with X cross or cabin box (often near 电梯/客梯/货梯)
- stairs: stair flight with parallel treads + break/arrow line (often near 上/下/楼梯)
- sink: washbasin/counter sink (卫生间/男厕/女厕/茶水间/厨房)
- urinal: wall-mounted urinal(s) (usually in row in 男厕/卫生间)
- toilet: seated western toilet (tank + bowl in 卫生间/客房)
- bathtub: bathtub (rounded rectangle in 浴室/客房)
- squat_toilet: squat toilet pan (oblong/capsule in stalls of 男厕/女厕/卫生间)
- other_plumbing_fixture: mop sink / shower / washer / other sanitary fixture
- drain: drainage trench / floor drain / pipe (排水沟/地漏/集水坑/管道)
- table: desk / dining / conference table
- chair: chair / stool (often arranged around tables)
- bed: bed with pillows (卧室/客房/值班室)
- sofa: sofa / couch with backrest & armrests (休息/客厅/接待)
- opening: floor/slab/shaft opening usually marked with diagonal X or slash (管井/风井/管道井/留洞/板洞/采光井)
- glass: windows (3-4 tight parallel lines in wall openings) or curtain wall / glass partition
- wall: ordinary wall / shear wall (double-line walls)
- concrete_column: concrete column section (rect/L/T-shaped, often hatched/solid at beam/grid joints; KZ/GZ/Z)
- steel_column: steel column (H-section/box section; GZ/钢柱/HW/HM)
- concrete_beam: concrete beam double lines (KL/WKL/LL/JL/L/XL/梁)
- steel_beam: steel beam (GL/钢梁/HN/HM/HW/H-beam)
- parking_space: parking stall rectangle
- foundation: isolated/strip footing or pile cap (stepped/concentric rectangles; 独基/条基/承台/基础/JC/DJ/TJ/CT)
- pile: foundation pile circle/square (桩/ZJ/ZH/PHC)
- rebar: reinforcement bars with hooks/bends, slab bars, beam stirrups (near Φ/%%132/C8@200/B10/配筋)
- fire_hydrant: fire hydrant symbol box (消火栓/XHS)
- annotation: dimension lines, ticks, leaders, axis bubbles, elevation markers, title block, hatch/break lines
"""


@dataclasses.dataclass
class VLMConfig:
    base_url: str
    api_key: str = dataclasses.field(repr=False)
    model: str
    timeout_sec: float = 35.0
    max_workers: int = 10
    max_tokens: int = 4096
    max_sheets: int = 4
    cells_per_sheet: int = 6
    max_hunt_regions: int = 6
    enable_prototype_propagation: bool = True
    thinking_mode: str = "off"  # "off" (fast 3-8s, 0 reasoning overflow) | "auto" (model default)
    cost_in_per_m: float = 0.225
    cost_out_per_m: float = 0.90
    cost_cache_per_m: float = 0.006

    def safe_summary(self) -> dict[str, Any]:
        """Return non-secret config info safe to log or write to telemetry JSON."""
        return {
            "base_url": self.base_url,
            "model": self.model,
            "timeout_sec": self.timeout_sec,
            "max_workers": self.max_workers,
            "max_sheets": self.max_sheets,
            "max_hunt_regions": self.max_hunt_regions,
            "enable_prototype_propagation": self.enable_prototype_propagation,
            "thinking_mode": self.thinking_mode,
        }


def resolve_vlm_config(
    *,
    model_override: str | None = None,
    base_url_override: str | None = None,
    api_key_override: str | None = None,
    max_sheets: int = 4,
    thinking_mode: str | None = None,
) -> VLMConfig:
    """Resolve OpenAI-compatible VLM endpoint & key dynamically from environment variables."""
    env_key = api_key_override or os.environ.get("PNG2SVG_VLM_API_KEY", "").strip()
    env_url = base_url_override or os.environ.get("PNG2SVG_VLM_BASE_URL", "").strip()
    env_model = model_override or os.environ.get("PNG2SVG_VLM_MODEL", "").strip()
    env_timeout = float(os.environ.get("PNG2SVG_VLM_TIMEOUT", "35"))
    env_workers = int(os.environ.get("PNG2SVG_VLM_MAX_WORKERS", "10"))
    env_max_hunt = int(os.environ.get("PNG2SVG_VLM_MAX_HUNT", "6"))
    env_thinking = thinking_mode or os.environ.get("PNG2SVG_VLM_THINKING", "off").strip().lower()

    base_url = env_url
    api_key = env_key
    model = env_model
    cost_in, cost_out, cost_cache = 0.225, 0.90, 0.006

    if not api_key:
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not base_url:
        base_url = "https://api.sandbase.ai/v1"
    if not model:
        model = "deepseek/deepseek-v4.1-flash"

    return VLMConfig(
        base_url=base_url.rstrip("/"),
        api_key=api_key,
        model=model,
        timeout_sec=env_timeout,
        max_workers=env_workers,
        max_tokens=8192 if env_thinking != "off" else 4096,
        max_sheets=max_sheets,
        max_hunt_regions=env_max_hunt,
        thinking_mode=env_thinking,
        cost_in_per_m=cost_in,
        cost_out_per_m=cost_out,
        cost_cache_per_m=cost_cache,
    )


def _encode_png_data_url(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from model output (raw JSON, fenced block, or balanced braces)."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty model response")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Strip ```json ... ``` fence
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    if m:
        obj = json.loads(m.group(1))
        if isinstance(obj, dict):
            return obj

    # Find outermost balanced {...}
    start = text.find("{")
    if start >= 0:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        obj = json.loads(text[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                        break
    raise ValueError(f"Could not parse JSON object from response: {text[:240]}")


class VLMClient:
    """Thread-safe OpenAI-compatible multimodal client with JSON validation, retries, and telemetry."""

    def __init__(self, config: VLMConfig):
        if not config.api_key:
            raise RuntimeError(
                "No VLM API key found. Set PNG2SVG_VLM_API_KEY or OPENAI_API_KEY."
            )
        self.config = config
        self._session = requests.Session()
        self._terra = (
            config.base_url == "https://api.sandbase.ai/v1"
            and config.model == "openai/gpt-6.1-terra"
        )
        if self._terra:
            self._session.trust_env = False
            self._session.max_redirects = 0
        adapter = requests.adapters.HTTPAdapter(pool_connections=12, pool_maxsize=12)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    def call_json(
        self,
        *,
        task_name: str,
        system_prompt: str,
        user_text: str,
        image_paths: list[Path],
        max_retries: int = 2,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Execute one multimodal call expecting a strict JSON object response."""
        t0 = time.time()
        content_parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for p in image_paths:
            if p and p.is_file():
                content_parts.append({"type": "image_url", "image_url": {"url": _encode_png_data_url(p)}})

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_parts},
        ]

        use_json_mode = True
        total_prompt = 0
        total_comp = 0
        total_reason = 0
        total_cached = 0
        retries = 0
        last_err = ""

        for attempt in range(max_retries + 1):
            payload: dict[str, Any] = {
                "model": self.config.model,
                "messages": messages,
                "max_tokens": self.config.max_tokens,
                "temperature": 0.0,
            }
            if use_json_mode:
                payload["response_format"] = {"type": "json_object"}
            if self._terra:
                payload["reasoning_effort"] = "low"
            elif self.config.thinking_mode == "off":
                payload["thinking"] = {"type": "disabled"}

            try:
                resp = self._session.post(
                    f"{self.config.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.config.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.config.timeout_sec,
                    allow_redirects=not self._terra,
                )
            except requests.RequestException as e:
                last_err = f"network_error: {type(e).__name__}"
                retries += 1
                if attempt < max_retries:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                break

            if resp.status_code == 400 and use_json_mode and "response_format" in resp.text.lower():
                use_json_mode = False
                retries += 1
                continue

            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"http_{resp.status_code}"
                retries += 1
                if attempt < max_retries:
                    time.sleep(1.2 * (attempt + 1))
                    continue
                break

            if resp.status_code != 200:
                last_err = f"http_{resp.status_code}"
                break

            try:
                data = resp.json()
            except ValueError as e:
                last_err = f"invalid_http_json: {e}"
                retries += 1
                continue

            if self._terra and data.get("model") != self.config.model:
                last_err = "model_mismatch"
                break
            usage = data.get("usage") or {}
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            ct_det = usage.get("completion_tokens_details") or {}
            pt_det = usage.get("prompt_tokens_details") or {}
            rt = int(ct_det.get("reasoning_tokens") or 0)
            cached = int(pt_det.get("cached_tokens") or 0)
            total_prompt += pt
            total_comp += ct
            total_reason += rt
            total_cached += cached

            msg = ((data.get("choices") or [{}])[0].get("message") or {})
            raw_content = str(msg.get("content") or "").strip()
            try:
                parsed = _extract_json_object(raw_content)
                dt = round(time.time() - t0, 2)
                non_cached_in = max(0, total_prompt - total_cached)
                cost = (
                    non_cached_in * self.config.cost_in_per_m
                    + total_cached * self.config.cost_cache_per_m
                    + total_comp * self.config.cost_out_per_m
                ) / 1_000_000.0
                return parsed, {
                    "task": task_name,
                    "ok": True,
                    "response_model": data.get("model"),
                    "latency_sec": dt,
                    "prompt_tokens": total_prompt,
                    "completion_tokens": total_comp,
                    "reasoning_tokens": total_reason,
                    "cached_tokens": total_cached,
                    # The default tariff is for a different provider model.
                    "cost_usd": None if self._terra else round(cost, 6),
                    "retries": retries,
                    "error": None,
                }
            except ValueError as e:
                last_err = f"json_parse_error: {str(e)[:180]}"
                retries += 1
                if attempt < max_retries:
                    # Ask for clean JSON repair without re-sending image bytes twice
                    messages = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": content_parts},
                        {"role": "assistant", "content": raw_content[:1200] or "{}"},
                        {
                            "role": "user",
                            "content": "Your previous reply was not valid JSON. Return ONLY a single valid JSON object matching the schema, with no prose or markdown fences.",
                        },
                    ]
                    continue
                break

        dt = round(time.time() - t0, 2)
        non_cached_in = max(0, total_prompt - total_cached)
        cost = (
            non_cached_in * self.config.cost_in_per_m
            + total_cached * self.config.cost_cache_per_m
            + total_comp * self.config.cost_out_per_m
        ) / 1_000_000.0
        return None, {
            "task": task_name,
            "ok": False,
            "latency_sec": dt,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_comp,
            "reasoning_tokens": total_reason,
            "cached_tokens": total_cached,
            "cost_usd": None if self._terra else round(cost, 6),
            "retries": retries,
            "error": last_err,
        }


def build_fallback_audit_packet(
    prims: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
    texts: list[dict[str, Any]],
    geo_meta: dict[str, Any],
) -> dict[str, Any]:
    """Synthesize a v4-compatible audit_packet when running with v3 semantic fallback."""
    dtype = geo_meta.get("drawing_type", "architectural")
    subtype = geo_meta.get("drawing_subtype", "floorplan" if dtype == "architectural" else "structural_general")

    # Informative OCR keywords (Chinese room names, titles, structural callouts)
    kw_set: list[str] = []
    seen_kw: set[str] = set()
    for t in texts:
        if t.get("deleted"):
            continue
        s = (t.get("text") or "").strip()
        if not s or len(s) > 28:
            continue
        if re.search(r"[\u4e00-\u9fff]|^(KL|WKL|LL|JL|KZ|GZ|GL|JC|DJ|TJ|CT|ZJ|H\d|Φ|%%)", s):
            if s not in seen_kw:
                seen_kw.add(s)
                kw_set.append(s)
    kw_set = kw_set[:60]

    by_sem_prims: dict[str, int] = collections.Counter()
    by_sem_clusters: dict[str, list[str]] = collections.defaultdict(list)
    by_sem_confs: dict[str, list[float]] = collections.defaultdict(list)
    for p in prims:
        if p.get("deleted"):
            continue
        s = (p.get("semantic") or "").strip()
        if s in TARGET_SEMANTICS:
            by_sem_prims[s] += 1
    for c in clusters:
        s = (c.get("semantic") or "").strip()
        if s in TARGET_SEMANTICS:
            by_sem_clusters[s].append(c["id"])
            by_sem_confs[s].append(float(c.get("confidence", 0.78)))

    class_summaries = []
    for sem, pcnt in sorted(by_sem_prims.items(), key=lambda x: -x[1]):
        confs = by_sem_confs.get(sem) or [0.78]
        mconf = round(float(np.mean(confs)), 3)
        risk = "high" if (pcnt <= 6 or mconf < 0.55) else ("medium" if (pcnt <= 18 or mconf < 0.72) else "low")
        class_summaries.append(
            {
                "semantic": sem,
                "prim_count": pcnt,
                "cluster_count": len(by_sem_clusters.get(sem, [])),
                "cluster_ids": by_sem_clusters.get(sem, []),
                "mean_conf": mconf,
                "risk": risk,
                "sources": ["offline"],
            }
        )

    uncertain_clusters = []
    for c in clusters:
        cid = c["id"]
        if cid in ("C_axis_bubbles", "C_exterior_ann", "C_grid_lines", "C_misc_small", "C_long_unlabeled"):
            continue
        sem = (c.get("semantic") or "").strip()
        hints_raw = c.get("ai_hints") or []
        top3 = []
        for h in hints_raw[:3]:
            m = re.match(r"([a-z_]+)\(([0-9.]+)\)", str(h))
            if m:
                top3.append({"semantic": m.group(1), "score": float(m.group(2)), "source": "onnx"})
            else:
                top3.append({"semantic": str(h), "score": 0.4, "source": "hint"})
        is_compact_unlab = (not sem) and int(c.get("count", len(c.get("prim_ids", [])))) >= 3
        is_uncertain_auto = bool(sem) and float(c.get("confidence", 0.85)) < 0.72
        if is_compact_unlab or is_uncertain_auto or top3:
            uncertain_clusters.append(
                {
                    "id": cid,
                    "bbox": c["bbox"],
                    "prim_ids": c["prim_ids"],
                    "count": c.get("count", len(c["prim_ids"])),
                    "types": c.get("types", {}),
                    "current_semantic": sem,
                    "top3_hints": top3,
                    "near_texts": c.get("near_texts", [])[:5],
                }
            )

    return {
        "drawing_type": dtype,
        "drawing_subtype": subtype,
        "ocr_keywords": kw_set,
        "class_summaries": class_summaries,
        "uncertain_clusters": uncertain_clusters,
    }


def _is_class_compatible_with_drawing(sem: str, drawing_type: str, drawing_subtype: str = "") -> bool:
    """Enforce coarse architectural vs structural domain compatibility to prevent cross-domain FP classes."""
    dt = (drawing_type or "").strip().lower()
    if dt == "architectural":
        return sem not in STRUCT_ONLY_CLASSES
    if dt == "structural":
        return sem not in ARCH_ONLY_CLASSES
    return True


def _is_protected_auto_class(
    sem: str,
    cs: dict[str, Any],
    audit_packet: dict[str, Any],
    dtype_flipped: bool,
) -> tuple[bool, str]:
    """Return (is_protected, reason_tag) for high-reliability offline classes.

    Used consistently across drop_classes, reclassify_classes, and Pass 2 QA so an
    already-protected fixture or steel/core class can never be wiped via reclassification.
    """
    risk = str(cs.get("risk", "medium")).lower()
    pcnt = int(cs.get("prim_count", 0))
    mconf = float(cs.get("mean_conf", 0.75))

    plumbing_fixtures = {"toilet", "squat_toilet", "sink", "urinal", "bathtub", "other_plumbing_fixture"}
    bedroom_fixtures = {"bed", "sofa"}
    kw_joined = " ".join(str(x) for x in (audit_packet.get("ocr_keywords") or []))
    sources_str = " ".join(str(x).lower() for x in (cs.get("sources") or []))
    has_onnx_src = any(k in sources_str for k in ("onnx", "yolo", "seg", "offline"))
    is_arch = (not dtype_flipped) and str(audit_packet.get("drawing_type") or "") == "architectural"

    if is_arch and has_onnx_src:
        if pcnt >= 20 and mconf >= 0.55 and sem in (plumbing_fixtures | bedroom_fixtures):
            return True, f"protect:{sem}(n={pcnt},risk={risk})"
        if (pcnt >= 8 and risk != "high") or (pcnt >= 10 and mconf >= 0.45 and sem in plumbing_fixtures):
            if sem in plumbing_fixtures and re.search(r"(厕|卫|浴|淋|洗|厨|茶水|标准间|客房|套房|宿舍|桑拿)", kw_joined):
                return True, f"protect:{sem}(n={pcnt},risk={risk})"
            if sem in bedroom_fixtures and pcnt >= 8 and risk != "high" and re.search(r"(卧|客|宿|值班|休|套房|标间|标准间|按摩)", kw_joined):
                return True, f"protect:{sem}(n={pcnt},risk={risk})"

    if (
        (not dtype_flipped)
        and sem in ("steel_beam", "steel_column")
        and str(audit_packet.get("drawing_subtype") or "") == "structural_steel"
        and risk != "high"
    ):
        return True, f"protect:{sem}(n={pcnt},risk={risk})"

    if (not dtype_flipped) and sem in ("concrete_column", "steel_column") and mconf >= 0.90:
        return True, f"protect_grid_col:{sem}(n={pcnt},conf={mconf})"

    if (not dtype_flipped) and sem == "opening" and mconf >= 0.85 and pcnt >= 2:
        return True, f"protect_geo_opening:{sem}(n={pcnt},conf={mconf})"

    if (not dtype_flipped) and sem == "other_plumbing_fixture" and mconf >= 0.86 and pcnt >= 4:
        return True, f"protect_geo_plumb:{sem}(n={pcnt},conf={mconf})"

    if (not dtype_flipped) and sem == "sofa" and mconf >= 0.88 and pcnt >= 10:
        return True, f"protect_geo_sofa:{sem}(n={pcnt},conf={mconf})"

    if risk == "low" and mconf >= 0.80 and not dtype_flipped:
        return True, f"protect_core:{sem}(n={pcnt},conf={mconf},risk={risk})"

    return False, ""


def _select_clusters_for_contact_sheets(
    clusters: list[dict[str, Any]],
    audit_packet: dict[str, Any],
    max_clusters: int = 24,
) -> list[dict[str, Any]]:
    """Rank and pick the highest-ROI compact clusters for parallel contact-sheet VLM auditing."""
    cl_by_id = {c["id"]: c for c in clusters}
    cand_map: dict[str, dict[str, Any]] = {}
    dtype = str(audit_packet.get("drawing_type") or "architectural").lower()
    subtype = str(audit_packet.get("drawing_subtype") or "").lower()
    auto_counts = {
        cs["semantic"]: int(cs.get("prim_count", 0))
        for cs in (audit_packet.get("class_summaries") or [])
        if cs.get("semantic")
    }

    # Collect wet-room anchor centers from existing plumbing detections so nearby unlabeled
    # fixtures (e.g., urinals / mop sinks / showers inside or adjacent to restrooms) are prioritized!
    wet_anchors: list[tuple[float, float]] = []
    need_wet_boost = dtype == "architectural" and any(
        auto_counts.get(k, 0) < 15 for k in ("urinal", "other_plumbing_fixture", "sink")
    )
    if need_wet_boost:
        for c in clusters:
            csem = (c.get("semantic") or "").strip()
            if csem in ("toilet", "squat_toilet", "sink", "bathtub", "urinal") and c.get("bbox"):
                b = c["bbox"]
                wet_anchors.append((0.5 * (float(b[0]) + float(b[2])), 0.5 * (float(b[1]) + float(b[3]))))

    # 1. Pull explicitly flagged uncertain_clusters from semantic_v4 audit_packet
    for uc in audit_packet.get("uncertain_clusters") or []:
        cid = uc.get("id")
        if not cid or cid in ("C_axis_bubbles", "C_exterior_ann", "C_grid_lines", "C_misc_small", "C_long_unlabeled"):
            continue
        merged = dict(uc)
        if cid in cl_by_id:
            merged.setdefault("prim_ids", cl_by_id[cid].get("prim_ids", []))
            merged.setdefault("bbox", cl_by_id[cid].get("bbox"))
            merged.setdefault("types", cl_by_id[cid].get("types", {}))
            merged.setdefault("near_texts", cl_by_id[cid].get("near_texts", []))
            merged.setdefault("count", cl_by_id[cid].get("count", len(merged.get("prim_ids", []))))
        if not merged.get("prim_ids") or not merged.get("bbox"):
            continue
        cand_map[cid] = merged

    # 2. Also include any compact unlabeled C0..CN clusters not already listed
    for c in clusters:
        cid = c["id"]
        if cid in cand_map:
            continue
        if cid in ("C_axis_bubbles", "C_exterior_ann", "C_grid_lines", "C_misc_small", "C_long_unlabeled"):
            continue
        sem = (c.get("semantic") or "").strip()
        if sem:
            continue
        cnt = int(c.get("count", len(c.get("prim_ids", []))))
        if cnt < 3:
            continue
        bx0, by0, bx1, by1 = c["bbox"]
        if max(bx1 - bx0, by1 - by0) > 850.0:
            continue
        hints_raw = c.get("ai_hints") or []
        top3 = []
        for h in hints_raw[:3]:
            if isinstance(h, dict):
                top3.append(h)
            else:
                m = re.match(r"([a-z_]+)\(([0-9.]+)\)", str(h))
                if m:
                    top3.append({"semantic": m.group(1), "score": float(m.group(2)), "source": "hint"})
        cand_map[cid] = {
            "id": cid,
            "bbox": c["bbox"],
            "prim_ids": c["prim_ids"],
            "count": cnt,
            "types": c.get("types", {}),
            "current_semantic": "",
            "top3_hints": top3,
            "near_texts": c.get("near_texts", [])[:5],
        }

    # Priority scoring (apply overflow-tiebreak boosts ONLY when candidates exceed contact-sheet capacity,
    # keeping canonical cluster ordering stable on small drawings where all clusters already fit!)
    has_overflow = len(cand_map) > max_clusters
    scored: list[tuple[float, dict[str, Any]]] = []
    for cl in cand_map.values():
        bx0, by0, bx1, by1 = [float(v) for v in cl["bbox"]]
        span = max(bx1 - bx0, by1 - by0)
        if span > 1100.0:
            continue  # Canvas-wide clusters belong in Global Gatekeeper, not local crops
        cnt = int(cl.get("count", len(cl.get("prim_ids", []))))
        cur_sem = (cl.get("current_semantic") or "").strip()
        hints = cl.get("top3_hints") or []
        types = cl.get("types") or {}
        top_hint_score = 0.0
        for h in hints:
            if isinstance(h, dict):
                top_hint_score = max(top_hint_score, float(h.get("score", 0.0)))
            else:
                top_hint_score = max(top_hint_score, 0.35)

        score = 0.0
        if hints:
            score += (60.0 if has_overflow else 45.0) + 35.0 * top_hint_score
        if cur_sem:
            score += 40.0
        else:
            score += 20.0 + min(35.0, cnt * 1.4)
        near_txts = cl.get("near_texts") or []
        if near_txts:
            score += 8.0
            if has_overflow:
                nt_joined = " ".join(str(x) for x in near_txts)
                for target_cls, pat in OCR_CORROBORATION_PATTERNS.items():
                    if not _is_class_compatible_with_drawing(target_cls, dtype, subtype):
                        continue
                    if auto_counts.get(target_cls, 0) < 12 and pat.search(nt_joined):
                        score += 24.0
                        break
        if has_overflow:
            if not cur_sem and wet_anchors and 3 <= cnt <= 16 and span <= 120.0:
                cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                if any(math.hypot(cx - ax, cy - ay) <= 320.0 for ax, ay in wet_anchors):
                    score += 22.0
            if not cur_sem and (int(types.get("arc", 0)) > 0 or int(types.get("circle", 0)) > 0) and span <= 220.0:
                score += 10.0
            if not cur_sem and not hints and int(types.get("arc", 0)) == 0 and int(types.get("circle", 0)) == 0 and cnt >= 16 and span >= 220.0:
                score -= 14.0
        if span > 650.0:
            score -= 15.0
        scored.append((score, cl))

    scored.sort(key=lambda x: (-x[0], -int(x[1].get("count", 0))))
    return [cl for _, cl in scored[:max_clusters]]


def _run_global_gatekeeper(
    client: VLMClient,
    orig_img_p: Path,
    sem_img_p: Path,
    audit_packet: dict[str, Any],
    clusters: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Pass 1(a): Global Semantic Gatekeeper — kills false-positive classes & verifies drawing type."""
    sys_prompt = (
        "You are an expert Chinese architectural & structural CAD drawing auditor for a PNG-to-SVG competition.\n"
        "SCORING RULE (CRITICAL): Semantic score is Macro F1 over union(GT_classes, Pred_classes). "
        "Even ONE false-positive class adds +1 to the denominator and severely damages Macro F1! "
        "Conversely, dropping a genuinely false-positive class gives an immediate major score jump.\n\n"
        + CLASS_GUIDE_COMPACT
        + "\nReturn ONLY a strict JSON object matching this exact schema:\n"
        "{\n"
        '  "drawing_type_confirmed": "architectural" | "structural",\n'
        '  "drawing_subtype_confirmed": "<short subtype e.g. floorplan|beam_rebar|foundation|steel|roof>",\n'
        '  "drop_classes": [{"semantic": "<class>", "confidence": "high"|"medium", "reason": "<brief visual reason>"}],\n'
        '  "reclassify_classes": [{"from": "<old_class>", "to": "<new_class_or_annotation>", "confidence": "high"|"medium", "reason": "<brief reason>"}],\n'
        '  "cluster_labels": [{"id": "<cluster_id>", "semantic": "<valid_class_or_annotation_or_empty>", "confidence": "high"|"medium", "reason": "<brief reason>"}],\n'
        '  "expected_present_classes": ["<classes visually confirmed present in this drawing>"],\n'
        '  "notes": "<1 concise sentence>"\n'
        "}\n"
        "RULES:\n"
        "1. Carefully inspect BOTH Image 1 (original CAD drawing) and Image 2 (current color-coded semantic map + legend).\n"
        "2. Put a class in `drop_classes` ONLY if it is clearly a FALSE POSITIVE for this drawing (e.g. 'stairs' on a structural foundation/beam plan, 'bed'/'bathtub' in a basement equipment/garage plan, 'steel_beam' on a pure concrete plan). NEVER drop a class that is genuinely present!\n"
        "3. Small sanitary/furniture fixtures (toilet, squat_toilet, sink, urinal, bathtub, bed, sofa, chair, table) are tiny at full-drawing zoom and were detected by a high-resolution ONNX detector: NEVER drop or swap squat_toilet vs toilet inside a labeled bathroom/男厕/女厕/卫生间; only drop a small fixture class if the drawing clearly has NO such rooms at all (e.g. structural drawing).\n"
        "4. Use `reclassify_classes` ONLY when the drawing type itself was misclassified (e.g. architectural 'wall' predicted on a structural foundation/beam plan). NEVER swap all `concrete_beam` -> `steel_beam` or `concrete_column` -> `steel_column` on hybrid drawings where concrete & steel members coexist!\n"
        "5. Use `cluster_labels` ONLY for macro clusters whose label should CHANGE (e.g. labeling `C_long_unlabeled` or clearing a bad cluster). Do NOT echo unchanged `C_auto_*` clusters!\n"
        "6. Keep `expected_present_classes` strictly limited to classes you actually see clear evidence for in the drawing/OCR."
    )

    macro_clusters = []
    for c in clusters:
        if c["id"] == "C_long_unlabeled" or c["id"].startswith("C_auto_"):
            macro_clusters.append(
                {
                    "id": c["id"],
                    "semantic": c.get("semantic", ""),
                    "count": c.get("count", len(c.get("prim_ids", []))),
                    "types": c.get("types", {}),
                    "confidence": c.get("confidence"),
                    "near_texts": (c.get("near_texts") or [])[:4],
                }
            )

    summary_payload = {
        "offline_drawing_type": audit_packet.get("drawing_type"),
        "offline_drawing_subtype": audit_packet.get("drawing_subtype"),
        "ocr_keywords": (audit_packet.get("ocr_keywords") or [])[:50],
        "predicted_class_summaries": audit_packet.get("class_summaries") or [],
        "macro_clusters": macro_clusters[:20],
    }
    user_text = (
        "Image 1 is the original CAD drawing (with coordinate grid). "
        "Image 2 is the current offline semantic map (colored vectors over faint original ink, legend at bottom).\n"
        "Audit the predicted classes for false positives, class swaps, and expected present classes:\n"
        + json.dumps(summary_payload, ensure_ascii=False)
    )
    return client.call_json(
        task_name="global_gatekeeper",
        system_prompt=sys_prompt,
        user_text=user_text,
        image_paths=[orig_img_p, sem_img_p],
    )


def _run_contact_sheet_auditor(
    client: VLMClient,
    sheet: dict[str, Any],
    drawing_type: str,
    drawing_subtype: str,
    confirmed_classes: list[str],
    ocr_keywords: list[str],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Pass 1(b): Audit one 6-cell side-by-side (Context | Highlighted Cluster) contact sheet."""
    sys_prompt = (
        "You are an expert CAD symbol & component classifier auditing zoomed cluster crops from a Chinese CAD drawing.\n"
        "Each cell in the contact sheet shows ONE cluster:\n"
        "- LEFT panel ('CONTEXT'): wider surrounding drawing with a GREEN box showing where the cluster sits (read room/component labels here!).\n"
        "- RIGHT panel ('TARGET Cxx (RED)'): zoomed crop with the exact primitives in that cluster highlighted in VIVID RED (neighboring primitives in pale gray-blue).\n\n"
        "CRITICAL PRECISION RULES:\n"
        "1. Look STRICTLY at the VIVID RED primitives (NOT the pale gray-blue neighboring primitives, which are already labeled!). If the RED lines are partition/stall/room walls wrapping around gray-blue toilets, doors, or elevator X-boxes, label them 'wall', NOT the fixture or elevator beside them!\n"
        "2. Semantic Macro F1 severely penalizes introducing a FALSE-POSITIVE class! Only assign a target component class if the RED primitives clearly form that CAD symbol.\n"
        "3. If the red primitives are dimension lines, leaders, break lines, hatch, arrows, title block, unmasked rotated/vertical CAD text vectorized as tiny jagged red strokes, or ambiguous fragments, output 'annotation' or '' (NEVER mislabel text strokes as 'rebar'!).\n"
        "4. Distinguish carefully: 'glass' = 3-4 tightly spaced parallel window lines inside a wall gap; 'elevator' = elevator shaft X-cross + cabin box (near 电梯/客梯/货梯); 'opening' = shaft/slab hole marked with diagonal X/slash (near 管井/风井/电井/预留孔/留洞/板洞) without an elevator cabin.\n\n"
        + CLASS_GUIDE_COMPACT
        + "\nReturn ONLY a strict JSON object:\n"
        "{\n"
        '  "cluster_decisions": [\n'
        '    {"id": "C0", "semantic": "<one of the 30 classes, \'annotation\', or \'\'>", "confidence": "high"|"medium"|"low", "reason": "<very short visual reason>"}\n'
        "  ]\n"
        "}"
    )

    cell_meta = []
    for cl in sheet["clusters"]:
        hints_clean = []
        for h in (cl.get("top3_hints") or [])[:3]:
            if isinstance(h, dict):
                hints_clean.append(f"{h.get('semantic')}({float(h.get('score', 0)):.2f})")
            else:
                hints_clean.append(str(h))
        cell_meta.append(
            {
                "id": cl["id"],
                "count": cl.get("count", len(cl.get("prim_ids", []))),
                "types": cl.get("types", {}),
                "current_semantic": cl.get("current_semantic") or "",
                "hints": hints_clean,
                "near_texts": (cl.get("near_texts") or [])[:5],
            }
        )

    user_text = (
        f"Drawing type: {drawing_type} ({drawing_subtype}). "
        f"Already detected classes: {confirmed_classes}. "
        f"Key drawing OCR terms: {ocr_keywords[:25]}.\n"
        "Classify EVERY cluster cell shown in the contact sheet image:\n"
        + json.dumps(cell_meta, ensure_ascii=False)
    )
    return client.call_json(
        task_name=f"contact_sheet_{sheet['sheet_index']}",
        system_prompt=sys_prompt,
        user_text=user_text,
        image_paths=[Path(sheet["image_path"])],
    )


def _run_ocr_auditor(
    client: VLMClient,
    review_img_p: Path,
    review_items: list[dict[str, Any]],
    drawing_type: str,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Pass 1(c): Audit low-confidence OCR detections from ocr_review.png montage."""
    sys_prompt = (
        "You are an expert CAD drawing OCR auditor reviewing a numbered montage of low-confidence OCR detections.\n"
        "Each cell header shows: `T<id> (score, angle): <current_ocr_text>`, and below it is the cropped image patch (vertical text has already been rotated upright for easy reading).\n"
        "CAD TEXT CONVENTIONS:\n"
        "- Scales use ASCII colon: `1:100`, `1:50` (NOT full-width `：`).\n"
        "- Structural rebar/beams: `KL1(2)`, `WKL2`, `LL1`, `C8@200`, `B10@150`, `Φ8@100/200`, `2C20`, `±0.000`.\n"
        "- Architectural labels: `上`, `下`, `电梯`, `男厕`, `女厕`, `卫生间`, `楼梯间`, `办公室`, `地下室平面图`, axis bubbles `1..30`, `A..Z`.\n"
        "- KEEP REAL AXIS BUBBLE LABELS: digits/letters inside circular axis bubbles (e.g. `1`, `11`, `A`, `E`, `F`, `1/A`) ARE REAL TEXT — NEVER delete them! Only update them if the text inside the circle was misread.\n"
        "- FALSE DETECTIONS to DELETE: pure line intersections, door arcs, toilet stalls, urinal symbols, cross-hatching, dimension arrows/ticks, empty circles, or fixture shapes misread as stray letters/digits/punctuation/garbage Chinese.\n\n"
        "RULES:\n"
        "1. ONLY include items that truly need `delete` or `update`. Omit items whose current text is already correct or unclear!\n"
        "2. Set `confidence` to `high` ONLY when the cropped ink is unmistakable.\n"
        "3. Return ONLY a strict JSON object:\n"
        "{\n"
        '  "text_edits": [\n'
        '    {"action": "delete"|"update", "id": "T12", "text": "<corrected text if update>", "confidence": "high"|"medium", "reason": "<short>"}\n'
        "  ]\n"
        "}"
    )

    items_compact = [
        {"id": it["id"], "text": it["text"], "score": it["score"], "angle": it.get("angle", 0)}
        for it in review_items[:36]
    ]
    user_text = (
        f"Drawing type: {drawing_type}. Review the montage image and return ONLY necessary delete/update fixes:\n"
        + json.dumps(items_compact, ensure_ascii=False)
    )
    return client.call_json(
        task_name="ocr_auditor",
        system_prompt=sys_prompt,
        user_text=user_text,
        image_paths=[review_img_p],
    )


def _line_angle_deg(p: dict[str, Any]) -> float:
    return math.degrees(math.atan2(p["y2"] - p["y1"], p["x2"] - p["x1"])) % 180.0


def _filter_cluster_prims_for_semantic(
    sem: str,
    cl_prims: list[dict[str, Any]],
) -> list[int]:
    """Apply general CAD geometric sub-filtering when labeling a potentially mixed cluster.

    Prevents mixed union-find clusters (e.g. a footing box with attached dimension/leader lines,
    or wall jambs next to an already-labeled door) from injecting false-positive primitives.
    """
    if not cl_prims:
        return []

    # 1. Swing doors MUST contain valid door swing arc(s) (r>=18) + at least 1 geometrically paired radial leaf line
    if sem in ("single_leaf_door", "double_leaf_door", "unequal_leaf_double_door"):
        door_arcs = [
            p
            for p in cl_prims
            if p["type"] == "arc" and 18.0 <= float(p.get("r", 0.0)) <= 85.0 and 40.0 <= float(p.get("span_deg", 0.0)) <= 135.0
        ]
        if not door_arcs:
            return []
        keep: set[int] = set()
        for a in door_arcs:
            cx, cy, r = float(a["cx"]), float(a["cy"]), float(a["r"])
            ps = (float(a["sx"]), float(a["sy"]))
            pe = (float(a["ex"]), float(a["ey"]))
            paired_leaf = False
            for lp in cl_prims:
                if lp["type"] != "line":
                    continue
                L = float(lp.get("length", 0.0))
                if not (0.50 * r <= L <= 1.45 * r):
                    continue
                q0 = (float(lp["x1"]), float(lp["y1"]))
                q1 = (float(lp["x2"]), float(lp["y2"]))
                for c_end, tip_end in ((q0, q1), (q1, q0)):
                    if math.hypot(c_end[0] - cx, c_end[1] - cy) <= max(9.0, 0.28 * r):
                        if min(math.hypot(tip_end[0] - ps[0], tip_end[1] - ps[1]), math.hypot(tip_end[0] - pe[0], tip_end[1] - pe[1])) <= max(10.0, 0.30 * r):
                            keep.add(lp["id"])
                            paired_leaf = True
                            break
            if paired_leaf:
                keep.add(a["id"])
        return sorted(keep) if len(keep) >= 2 else []

    # 2. Foundation footings in mixed clusters (with attached leaders/dim lines/inner column stubs):
    #    Keep ONLY axis-aligned orthogonal lines belonging to footing rectangles / parallel footing pairs (>= 36px)!
    if sem == "foundation" and len(cl_prims) >= 8:
        h_lines = []
        v_lines = []
        for p in cl_prims:
            if p["type"] != "line":
                continue
            L = float(p.get("length", 0.0))
            if L < 36.0:
                continue
            ang = _line_angle_deg(p)
            if ang <= 3.0 or ang >= 177.0:
                x0, x1 = min(p["x1"], p["x2"]), max(p["x1"], p["x2"])
                ym = 0.5 * (p["y1"] + p["y2"])
                h_lines.append((p["id"], x0, x1, ym, x1 - x0))
            elif abs(ang - 90.0) <= 3.0:
                y0, y1 = min(p["y1"], p["y2"]), max(p["y1"], p["y2"])
                xm = 0.5 * (p["x1"] + p["x2"])
                v_lines.append((p["id"], y0, y1, xm, y1 - y0))

        rect_keep: set[int] = set()
        tol = 10.0
        for i in range(len(h_lines)):
            p1, x0a, x1a, ya, _ = h_lines[i]
            for j in range(i + 1, len(h_lines)):
                p2, x0b, x1b, yb, _ = h_lines[j]
                dy = abs(yb - ya)
                if dy < 36.0 or abs(x0a - x0b) > tol or abs(x1a - x1b) > tol:
                    continue
                lx, rx = 0.5 * (x0a + x0b), 0.5 * (x1a + x1b)
                ty, by = min(ya, yb), max(ya, yb)
                left_v = [pv for pv, y0v, y1v, xv, _ in v_lines if abs(xv - lx) <= tol and abs(y0v - ty) <= tol and abs(y1v - by) <= tol]
                right_v = [pv for pv, y0v, y1v, xv, _ in v_lines if abs(xv - rx) <= tol and abs(y0v - ty) <= tol and abs(y1v - by) <= tol]
                if left_v and right_v:
                    rect_keep.update([p1, p2, left_v[0], right_v[0]])
        if rect_keep:
            return sorted(rect_keep)
        # Fallback: parallel horizontal/vertical pairs of footing edges (no angled leaders, no ticks)
        pair_keep: set[int] = set()
        for group in (h_lines, v_lines):
            for i in range(len(group)):
                p1, a0, a1, c1, l1 = group[i]
                for j in range(i + 1, len(group)):
                    p2, b0, b1, c2, l2 = group[j]
                    gap = abs(c2 - c1)
                    ov = min(a1, b1) - max(a0, b0)
                    if gap >= 36.0 and ov >= 0.75 * min(l1, l2) and 0.7 * l1 <= l2 <= 1.4 * l1:
                        pair_keep.add(p1)
                        pair_keep.add(p2)
        return sorted(pair_keep)

    # 3. Line-only structural/architectural classes (keep short window mullions/wall end-caps >= 2-4px!)
    if sem == "glass":
        return [p["id"] for p in cl_prims if p["type"] == "line" and float(p.get("length", 0.0)) >= 2.0]

    if sem == "wall":
        return [p["id"] for p in cl_prims if p["type"] == "line" and float(p.get("length", 0.0)) >= 4.0]

    if sem in ("concrete_beam", "steel_beam", "grid"):
        return [p["id"] for p in cl_prims if p["type"] == "line" and float(p.get("length", 0.0)) >= 12.0]

    if sem == "concrete_column":
        return [p["id"] for p in cl_prims if p["type"] == "line" and 8.0 <= float(p.get("length", 0.0)) <= 140.0]

    if sem == "stairs":
        return [
            p["id"]
            for p in cl_prims
            if p["type"] == "line" or (p["type"] == "arc" and float(p.get("r", 999.0)) <= 24.0)
        ]

    if sem == "rebar":
        # Giant >= 45-prim structural clusters are mixed beam/dimension assemblies, not pure rebar
        if len(cl_prims) >= 45:
            return []
        xs = [v for p in cl_prims for v in (float(p["bbox"][0]), float(p["bbox"][2]))]
        ys = [v for p in cl_prims for v in (float(p["bbox"][1]), float(p["bbox"][3]))]
        span = max(max(xs) - min(xs), max(ys) - min(ys))
        # Reject curved structural beam/opening assemblies mistaken for rebar
        if any(p["type"] == "arc" for p in cl_prims) and span > 150.0:
            return []
        line_lens = [float(p.get("length", 0.0)) for p in cl_prims if p["type"] == "line"]
        if not line_lens:
            return []
        med_len = float(np.median(line_lens))
        frac_tiny = sum(1 for L in line_lens if L < 9.0) / max(1, len(line_lens))
        # Reject unmasked vertical/rotated OCR text strokes vectorized as dense tiny jagged fragments
        if med_len < 10.0 and frac_tiny > 0.45:
            return []
        if len(cl_prims) >= 20:
            return [p["id"] for p in cl_prims if p["type"] == "line" and 6.0 <= float(p.get("length", 0.0)) <= 55.0]
        return [p["id"] for p in cl_prims if p["type"] == "line" and float(p.get("length", 0.0)) >= 4.0]

    if sem == "opening":
        # Reject pure long straight walls without any diagonal/cross or compact rectangular box
        xs = [v for p in cl_prims for v in (float(p["bbox"][0]), float(p["bbox"][2]))]
        ys = [v for p in cl_prims for v in (float(p["bbox"][1]), float(p["bbox"][3]))]
        bw, bh = (max(xs) - min(xs)), (max(ys) - min(ys))
        has_diag = any(
            p["type"] == "line"
            and float(p.get("length", 0.0)) >= 10.0
            and (12.0 <= _line_angle_deg(p) <= 78.0 or 102.0 <= _line_angle_deg(p) <= 168.0)
            for p in cl_prims
        )
        if not has_diag and max(bw, bh) > 160.0:
            return []
        return [p["id"] for p in cl_prims]

    # 4. Compact fixture / furniture / elevator clusters -> keep all primitives
    return [p["id"] for p in cl_prims]


def _text_bbox(t: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """Extract [x0, y0, x1, y1] bounding box from an ocr_v4 text entry."""
    tight = t.get("tight")
    if isinstance(tight, (list, tuple)) and len(tight) == 4:
        x0, y0, x1, y1 = [float(v) for v in tight]
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    poly = t.get("poly") or t.get("box")
    if isinstance(poly, (list, tuple)) and len(poly) >= 4 and isinstance(poly[0], (list, tuple)):
        xs = [float(pt[0]) for pt in poly]
        ys = [float(pt[1]) for pt in poly]
        return (min(xs), min(ys), max(xs), max(ys))
    if "x" in t and "y" in t:
        x, y = float(t["x"]), float(t["y"])
        fs = float(t.get("font_size", 20.0))
        return (x - fs, y - fs, x + fs, y + fs)
    return None


def _build_keyword_hunt_regions(
    *,
    gray: np.ndarray,
    prims: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
    texts: list[dict[str, Any]],
    audit_packet: dict[str, Any],
    work_dir: Path,
    max_regions: int = 5,
) -> list[dict[str, Any]]:
    """Build up to `max_regions` crisp Keyword-Triggered Hunt ROIs for missing/under-detected classes.

    Strictly general CAD domain logic:
    - Triggers ONLY when OCR room/component terminology exists AND the corresponding class is missing or low offline.
    - Filters out empty/unfurnished rooms using local compact primitive density.
    - Merges nearby/overlapping trigger seeds into clean non-overlapping 380..980px crops.
    """
    if max_regions <= 0:
        return []
    H, W = gray.shape
    dtype = str(audit_packet.get("drawing_type") or "architectural").lower()
    subtype = str(audit_packet.get("drawing_subtype") or "").lower()
    auto_counts = {
        cs["semantic"]: int(cs.get("prim_count", 0))
        for cs in (audit_packet.get("class_summaries") or [])
        if cs.get("semantic")
    }

    # Pre-index compact interior primitives for fast empty-room filtering
    compact_prims: list[tuple[float, float, str]] = []
    for p in prims:
        if p.get("deleted"):
            continue
        sem = (p.get("semantic") or "").strip()
        if sem in ("grid", "annotation"):
            continue
        px0, py0, px1, py1 = p["bbox"]
        pw, ph = px1 - px0, py1 - py0
        if max(pw, ph) <= 185.0:
            compact_prims.append((0.5 * (px0 + px1), 0.5 * (py0 + py1), sem))

    def _local_compact_count(cx: float, cy: float, radius: float = 230.0) -> tuple[int, int]:
        tot = 0
        unlab = 0
        r2 = radius * radius
        for px, py, s in compact_prims:
            dx, dy = px - cx, py - cy
            if dx * dx + dy * dy <= r2:
                if s in ("", "wall", "chair", "bed", "table", "sofa", "other_plumbing_fixture", "sink", "urinal", "opening", "steel_column"):
                    tot += 1
                    if not s:
                        unlab += 1
        return tot, unlab

    # Collect trigger seeds: {bbox, zone_type, candidates, texts, pad}
    all_ocr_joined = " ".join(str(t.get("text") or "") for t in texts if not t.get("deleted"))
    has_lounge_ocr = bool(re.search(r"(休息|客厅|接待|贵宾|按摩|会客|起居|茶室|大堂)", all_ocr_joined))
    raw_seeds: list[dict[str, Any]] = []
    for spec in HUNT_ZONE_SPECS:
        if dtype not in spec["drawing_types"]:
            continue
        active_cands = [
            cls
            for cls, thresh in spec["candidates"]
            if _is_class_compatible_with_drawing(cls, dtype, subtype) and auto_counts.get(cls, 0) < thresh
        ]
        # Only hunt 'sofa' near reception/desk zones when the drawing itself has lounge/reception-hall OCR!
        if spec["zone_type"] == "desk_conference" and "sofa" in active_cands and not has_lounge_ocr:
            active_cands.remove("sofa")
        # In Chinese public restrooms, don't hunt western 'toilet' if 'squat_toilet' is already strongly detected (and vice versa),
        # and don't trigger restroom_missing solely for 'other_plumbing_fixture' (showers/saunas belong to wet_plumbing!)
        if spec["zone_type"] == "restroom_missing":
            if auto_counts.get("squat_toilet", 0) >= 15 and "toilet" in active_cands:
                active_cands.remove("toilet")
            if auto_counts.get("toilet", 0) >= 15 and "squat_toilet" in active_cands:
                active_cands.remove("squat_toilet")
            if active_cands == ["other_plumbing_fixture"]:
                active_cands = []
        if not active_cands:
            continue
        pat: re.Pattern[str] = spec["regex"]
        min_comp = int(spec.get("min_local_compact", 4))
        pad = float(spec.get("pad", 190))

        for t in texts:
            if t.get("deleted"):
                continue
            txt = str(t.get("text") or "").strip()
            if not txt or len(txt) > 26:
                continue
            if not pat.search(txt):
                continue
            tb = _text_bbox(t)
            if tb is None:
                continue
            tcx, tcy = 0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])
            # Ignore title-block text outside drawing body
            if tcy > H * 0.94 or tcy < H * 0.04:
                continue
            loc_tot, loc_unlab = _local_compact_count(tcx, tcy, radius=max(210.0, pad))
            if loc_tot < min_comp:
                continue
            raw_seeds.append(
                {
                    "bbox": [tb[0], tb[1], tb[2], tb[3]],
                    "zone_type": spec["zone_type"],
                    "candidates": list(active_cands),
                    "texts": [txt],
                    "pad": pad,
                    "unlab_hint": loc_unlab,
                }
            )

    # Bonus general hotel/residential CAD rule:
    # If beds are already detected on an architectural floorplan and tables/chairs are under-detected,
    # seed Hunt ROIs around furnished bedroom clusters to detect coffee tables, desks & paired chairs!
    if dtype == "architectural" and auto_counts.get("bed", 0) >= 12 and (
        auto_counts.get("table", 0) < 15 or auto_counts.get("chair", 0) < 40
    ):
        bed_cands = [
            c for c in ("table", "chair")
            if (c == "table" and auto_counts.get("table", 0) < 15)
            or (c == "chair" and auto_counts.get("chair", 0) < 40)
        ]
        bed_pts = [
            (0.5 * (p["bbox"][0] + p["bbox"][2]), 0.5 * (p["bbox"][1] + p["bbox"][3]), p["bbox"])
            for p in prims
            if not p.get("deleted") and (p.get("semantic") or "") == "bed"
        ]
        # Simple spatial grouping of bed primitives into distinct furnished rooms (radius <= 240px)
        room_groups: list[list[tuple[float, float, list[float]]]] = []
        for bp in bed_pts:
            placed = False
            for grp in room_groups:
                if any(math.hypot(bp[0] - g[0], bp[1] - g[1]) <= 240.0 for g in grp):
                    grp.append(bp)
                    placed = True
                    break
            if not placed:
                room_groups.append([bp])
        room_groups.sort(key=lambda g: -len(g))
        for grp in room_groups[:2]:
            if len(grp) < 12 or not bed_cands:
                continue
            gx0 = min(g[2][0] for g in grp)
            gy0 = min(g[2][1] for g in grp)
            gx1 = max(g[2][2] for g in grp)
            gy1 = max(g[2][3] for g in grp)
            raw_seeds.append(
                {
                    "bbox": [gx0, gy0, gx1, gy1],
                    "zone_type": "furnished_bedroom",
                    "candidates": list(bed_cands),
                    "texts": ["[furnished_bed_room]"],
                    "pad": 210.0,
                    "unlab_hint": len(grp),
                }
            )

    # Geometry-Triggered Sanitary-Zone Discovery (works EVEN when restrooms have no '男厕'/'卫生间' OCR text!):
    # Public squat-toilet restrooms almost always house adjacent wall-mounted urinals and/or stall cubicle
    # partitions & washbasin vanities (`other_plumbing_fixture`). Cluster confirmed `squat_toilet` primitives
    # and seed Hunt ROIs ONLY where dense unlabeled/wall compact geometry sits directly adjacent!
    if dtype == "architectural" and auto_counts.get("squat_toilet", 0) >= 6 and (
        auto_counts.get("urinal", 0) == 0 or auto_counts.get("other_plumbing_fixture", 0) < 12
    ):
        san_cands = [
            c for c in ("urinal", "other_plumbing_fixture")
            if (c == "urinal" and auto_counts.get("urinal", 0) == 0)
            or (c == "other_plumbing_fixture" and auto_counts.get("other_plumbing_fixture", 0) < 12)
        ]
        bt_pts = [
            (0.5 * (p["bbox"][0] + p["bbox"][2]), 0.5 * (p["bbox"][1] + p["bbox"][3]))
            for p in prims
            if not p.get("deleted") and (p.get("semantic") or "") == "bathtub"
        ]
        # Exclude hotel/residential suite bathrooms containing bathtubs so sanitary_fixture_zone focuses
        # cleanly on public multi-stall restrooms (where urinals & stall cubicle partitions actually sit!)
        sq_pts = [
            (0.5 * (p["bbox"][0] + p["bbox"][2]), 0.5 * (p["bbox"][1] + p["bbox"][3]), p["bbox"])
            for p in prims
            if not p.get("deleted")
            and (p.get("semantic") or "") == "squat_toilet"
            and not any(
                math.hypot(0.5 * (p["bbox"][0] + p["bbox"][2]) - bx, 0.5 * (p["bbox"][1] + p["bbox"][3]) - by) <= 125.0
                for bx, by in bt_pts
            )
        ]
        san_groups: list[list[tuple[float, float, list[float]]]] = []
        for sp in sq_pts:
            placed = False
            for grp in san_groups:
                if any(math.hypot(sp[0] - g[0], sp[1] - g[1]) <= 260.0 for g in grp):
                    grp.append(sp)
                    placed = True
                    break
            if not placed:
                san_groups.append([sp])
        san_groups.sort(key=lambda g: -len(g))
        for grp in san_groups[:2]:
            if len(grp) < 4 or not san_cands:
                continue
            gx0 = min(g[2][0] for g in grp)
            gy0 = min(g[2][1] for g in grp)
            gx1 = max(g[2][2] for g in grp)
            gy1 = max(g[2][3] for g in grp)
            gcx, gcy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
            loc_tot_s, loc_unlab_s = _local_compact_count(gcx, gcy, radius=260.0)
            if loc_unlab_s < 8:
                continue
            raw_seeds.append(
                {
                    "bbox": [gx0, gy0, gx1, gy1],
                    "zone_type": "sanitary_fixture_zone",
                    "candidates": list(san_cands),
                    "texts": ["[public_restroom_squat_zone]"],
                    "pad": 250.0,
                    "pad_x": 350.0,
                    "pad_y": 190.0,
                    "unlab_hint": loc_unlab_s,
                }
            )

    if not raw_seeds:
        return []

    # Expand seeds to candidate ROIs and merge spatially overlapping/adjacent ROIs (union <= 980px)
    expanded: list[dict[str, Any]] = []
    for s in raw_seeds:
        pad_x = float(s.get("pad_x", s["pad"]))
        pad_y = float(s.get("pad_y", s["pad"]))
        bx0 = max(0.0, s["bbox"][0] - pad_x)
        by0 = max(0.0, s["bbox"][1] - pad_y)
        bx1 = min(float(W), s["bbox"][2] + pad_x)
        by1 = min(float(H), s["bbox"][3] + pad_y)
        # Ensure minimum readable crop span >= 360px
        if bx1 - bx0 < 360.0:
            mid = 0.5 * (bx0 + bx1)
            bx0, bx1 = max(0.0, mid - 180.0), min(float(W), mid + 180.0)
        if by1 - by0 < 360.0:
            mid = 0.5 * (by0 + by1)
            by0, by1 = max(0.0, mid - 180.0), min(float(H), mid + 180.0)
        expanded.append(
            {
                "bbox": [bx0, by0, bx1, by1],
                "zone_types": [s["zone_type"]],
                "candidates": list(s["candidates"]),
                "texts": list(s["texts"]),
                "seed_count": 1,
            }
        )

    def _zones_compatible(z1: list[str], z2: list[str]) -> bool:
        s1, s2 = set(z1), set(z2)
        return bool(s1 & s2)

    merged_rois: list[dict[str, Any]] = []
    for roi in expanded:
        rb = roi["bbox"]
        did_merge = False
        for m in merged_rois:
            if not _zones_compatible(roi["zone_types"], m["zone_types"]):
                continue
            mb = m["bbox"]
            # Check overlap or proximity (<= 50px gap) AND combined span <= 1040px for lounge/desk (860px otherwise)
            ux0, uy0 = min(rb[0], mb[0]), min(rb[1], mb[1])
            ux1, uy1 = max(rb[2], mb[2]), max(rb[3], mb[3])
            ov_x = min(rb[2], mb[2]) - max(rb[0], mb[0])
            ov_y = min(rb[3], mb[3]) - max(rb[1], mb[1])
            max_merge_span = 1040.0 if any(z in ("lounge_furniture", "desk_conference") for z in roi["zone_types"]) else 860.0
            if ov_x >= -50.0 and ov_y >= -50.0 and (ux1 - ux0) <= max_merge_span and (uy1 - uy0) <= max_merge_span:
                m["bbox"] = [ux0, uy0, ux1, uy1]
                for zt in roi["zone_types"]:
                    if zt not in m["zone_types"]:
                        m["zone_types"].append(zt)
                for c in roi["candidates"]:
                    if c not in m["candidates"]:
                        m["candidates"].append(c)
                for tx in roi["texts"]:
                    if tx not in m["texts"]:
                        m["texts"].append(tx)
                m["seed_count"] += roi["seed_count"]
                did_merge = True
                break
        if not did_merge:
            merged_rois.append(roi)

    # Rank merged ROIs by missing-class ROI value + local unlabeled/compact density
    scored_rois: list[tuple[float, dict[str, Any]]] = []
    for m in merged_rois:
        x0, y0, x1, y1 = m["bbox"]
        unlab_in = 0
        compact_in = 0
        for px, py, s in compact_prims:
            if x0 <= px <= x1 and y0 <= py <= y1:
                compact_in += 1
                if not s:
                    unlab_in += 1
        if compact_in < 4:
            continue
        zero_offline_cands = sum(1 for c in m["candidates"] if auto_counts.get(c, 0) == 0)
        roi_score = zero_offline_cands * 22.0 + len(m["candidates"]) * 7.0 + min(30.0, unlab_in * 0.45) + m["seed_count"] * 6.0
        # Give high priority to explicit high-precision triggers (shaft_opening, steel_column, fire_hydrant, wet_plumbing, furnished_bedroom, sanitary_fixture_zone)
        if any(z in ("shaft_opening", "steel_column", "fire_hydrant", "wet_plumbing", "furnished_bedroom", "sanitary_fixture_zone") for z in m["zone_types"]):
            roi_score += 28.0
        if any(re.search(r"(淋浴|服务台|预留孔|留洞|管井|风井)", tx) for tx in m["texts"]):
            roi_score += 18.0
        scored_rois.append((roi_score, m))

    scored_rois.sort(key=lambda x: -x[0])
    # Enforce zone diversity so one repetitive room type (e.g. multiple empty lounge rooms) never starves wet/desk/opening zones!
    picked_rois: list[dict[str, Any]] = []
    zone_counts: collections.Counter[str] = collections.Counter()
    for _, m in scored_rois:
        z_primary = m["zone_types"][0]
        max_per_zone = 2 if z_primary == "lounge_furniture" else 3
        if zone_counts[z_primary] >= max_per_zone:
            continue
        zone_counts[z_primary] += 1
        picked_rois.append(m)
        if len(picked_rois) >= max_regions:
            break

    hunt_regions: list[dict[str, Any]] = []
    for idx, m in enumerate(picked_rois, start=1):
        hunt_id = f"H{idx}"
        zlabel = "+".join(m["zone_types"][:2])
        out_p = work_dir / f"vlm_hunt_{idx}.png"
        meta = render_hunt_region_image(
            gray,
            prims,
            m["bbox"],
            out_p,
            hunt_id=hunt_id,
            zone_type=zlabel,
            target_classes=m["candidates"][:5],
            trigger_texts=m["texts"][:8],
        )
        hunt_regions.append(meta)
    return hunt_regions


def _run_targeted_hunt_auditor(
    client: VLMClient,
    region: dict[str, Any],
    drawing_type: str,
    drawing_subtype: str,
    confirmed_classes: list[str],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Pass 1(d): Targeted high-res room/zone hunt for missing classes inside triggered OCR zones."""
    cands = region["target_classes"]
    sys_prompt = (
        "You are an expert Chinese CAD drawing component hunter inspecting a high-resolution zoomed crop.\n"
        "You are given TWO pixel-aligned full-bleed images of the EXACT SAME crop (0..1000 spans the FULL image width & height):\n"
        "- Image 1: Raw black-on-white CAD ink with subtle 0..1000 coordinate grid.\n"
        "- Image 2: Current semantic labels over faint ink — DARK CHARCOAL primitives are <unlabeled>, BROWN primitives are labeled 'wall'.\n\n"
        "CRITICAL ANTI-HALLUCINATION RULES:\n"
        "1. Semantic Macro F1 severely penalizes FALSE-POSITIVE classes! MANY rooms labeled '会议室', '办公室', '卫厕', '休息大厅', or '按摩' in Chinese architectural plans are EMPTY/UNFURNISHED!\n"
        "2. If a candidate class is NOT unmistakably drawn as actual CAD furniture/fixture/shaft/column geometry inside this crop, DO NOT guess — return `\"detections\": []`!\n"
        "3. Output `confidence: \"high\"` ONLY when you can literally see the exact CAD symbol geometry for that object.\n"
        "4. Draw TIGHT bounding boxes `[x0, y0, x1, y1]` (in 0..1000 full-image coordinates) around EACH individual object (or tight row of identical fixtures). NEVER draw a giant box covering empty floor or exterior walls!\n"
        "5. Objects currently drawn in DARK CHARCOAL (<unlabeled>) OR BROWN ('wall') on Image 2 are prime targets when they are unmistakably furniture/fixtures/openings (DO NOT re-box items already colored in their own fixture class like purple beds or teal sinks!).\n\n"
        "CHINESE CAD SYMBOL CUES:\n"
        "- other_plumbing_fixture: wall-mounted shower heads (`花洒/淋浴喷头`) inside 淋浴 appearing as short perpendicular straight stems with a small dot/circle (`—●`) arranged in a row along walls, shower cubicle dividers, rectangular squat-toilet stall cubicle partition enclosures & angled stall doors surrounding squat toilets (DO box each bank of stall partitions around squat toilets as `other_plumbing_fixture`!), bathroom washbasin vanity countertops/ledges, sauna benches/heaters (`桑拿`), soaking tubs/pools (`热水/温水/冷水`), mop sinks (`拖布池`), or sanitary wash basins in `消毒间`.\n"
        "- sofa: rectangular couch/sofa with backrest & armrests, multi-seat tufted/dotted lobby sofas (rectangles containing regular rows of cushion dots/ticks `:::`) arranged along walls or in 休息大厅/按摩间/贵宾室/大堂/服务台 lobbies, or lounge benches.\n"
        "- table: double-line L-shaped or curved reception desk/counter drawn directly around 服务台/前台 (DO box these as `table` with high confidence!), conference/dining/office table, wall-mounted TV/study desk or dresser along room side walls in hotel bedrooms (NEVER box beds with pillows!), nightstand, OR small round coffee table (circle placed between two armchairs in guest rooms/lounges).\n"
        "- chair: armchairs/lounge chairs (often paired around a small round coffee table in hotel suites/lounges), desk chairs, or small chairs/stools (rounded or square seat with backrest) around tables, desks, or beds.\n"
        "- urinal: small wall-mounted tapered U-shaped / shield / bell / rounded-triangle urinal bowls (often with a tiny circular valve/drain inside, ~15-30px wide) mounted flush against a restroom wall in a row of 2-6 inside a men's restroom adjacent to squat-toilet stalls & sinks (even without a '男厕' text label! NOTE: in a restroom next to squat toilets, these wall-mounted tapered bowls are URINALS, NOT shower heads!).\n"
        "- opening: small shaft/hole box marked with diagonal X/slash OR small boxed hole directly pointed to by 预留孔/留洞/管井/风井/电井 (box ONLY the small hole rectangle itself, not the text!).\n"
        "- steel_column: H-section / I-section / small square/rectangular box steel column cross-section directly at a beam/grid joint next to GKZ/XZGKZ/钢柱. DO NOT box columns already colored dark-red/brown ('concrete_column') on Image 2 — ONLY box <unlabeled> (dark charcoal) steel column symbols!\n"
        "- fire_hydrant: small hydrant box symbol directly at 消火栓/XHS.\n\n"
        "Return ONLY a strict JSON object:\n"
        "{\n"
        '  "detections": [\n'
        '    {"semantic": "<MUST be one of the candidate classes>", "box_1000": [x0, y0, x1, y1], "confidence": "high"|"medium"|"low", "reason": "<brief visual proof>"}\n'
        "  ],\n"
        '  "notes": "<1 concise sentence>"\n'
        "}"
    )
    user_text = (
        f"Hunt Zone: {region['hunt_id']} ({region['zone_type']})\n"
        f"Drawing type: {drawing_type} ({drawing_subtype})\n"
        f"OCR triggers in crop: {region['trigger_texts']}\n"
        f"ONLY hunt these candidate classes: {cands}\n"
        f"Already confirmed drawing classes: {confirmed_classes}\n"
        "Inspect Image 1 (raw CAD ink) and Image 2 (current semantic labels). "
        "Return tight full-image 0..1000 boxes ONLY for unmistakably drawn instances of the candidate classes (or [] if none)."
    )
    imgs = [Path(region["image_path"])]
    if region.get("sem_image_path") and Path(region["sem_image_path"]).is_file():
        imgs.append(Path(region["sem_image_path"]))
    return client.call_json(
        task_name=f"hunt_{region['hunt_id']}_{region['zone_type']}",
        system_prompt=sys_prompt,
        user_text=user_text,
        image_paths=imgs,
    )


def _project_hunt_boxes_to_prims(
    *,
    hunt_results: list[tuple[dict[str, Any], dict[str, Any] | None]],
    prims: list[dict[str, Any]],
    audit_packet: dict[str, Any],
    confirmed_classes: set[str],
    dropped_set: set[str],
    already_prim_labels: dict[int, str],
) -> tuple[dict[int, str], list[str], dict[str, list[list[float]]]]:
    """Project high-confidence VLM Hunt boxes onto exact CAD primitives with ironclad anti-FP guards."""
    dtype = str(audit_packet.get("drawing_type") or "architectural").lower()
    subtype = str(audit_packet.get("drawing_subtype") or "").lower()
    per_sem_pids: dict[str, set[int]] = collections.defaultdict(set)
    per_sem_logs: dict[str, list[str]] = collections.defaultdict(list)
    per_sem_boxes: dict[str, list[list[float]]] = collections.defaultdict(list)
    reject_logs: list[str] = []

    for region, h_res in hunt_results:
        if not isinstance(h_res, dict):
            continue
        rx0, ry0, rx1, ry1 = [float(v) for v in region["bbox"]]
        rw, rh = max(1.0, rx1 - rx0), max(1.0, ry1 - ry0)
        allowed_cands = set(region.get("target_classes") or [])
        hid = region["hunt_id"]
        trig_joined = " ".join(str(x) for x in (region.get("trigger_texts") or []))

        for det in h_res.get("detections") or []:
            if not isinstance(det, dict):
                continue
            sem = str(det.get("semantic") or "").strip()
            conf = str(det.get("confidence") or "low").strip().lower()
            box = det.get("box_1000")
            if conf != "high":
                # Allow medium confidence ONLY for classes already confirmed on this drawing (0 new-class FP risk!)
                if not (conf == "medium" and sem in confirmed_classes):
                    continue
            if sem not in allowed_cands or sem not in TARGET_SEMANTICS or sem in dropped_set:
                continue
            if not _is_class_compatible_with_drawing(sem, dtype, subtype):
                continue
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            try:
                nx0, ny0, nx1, ny1 = [max(0.0, min(1000.0, float(v))) for v in box]
            except (TypeError, ValueError):
                continue
            if nx0 > nx1:
                nx0, nx1 = nx1, nx0
            if ny0 > ny1:
                ny0, ny1 = ny1, ny0
            nw, nh = nx1 - nx0, ny1 - ny0
            if nw < 15.0 or nh < 15.0:
                continue
            area_frac = (nw * nh) / 1_000_000.0
            if area_frac > 0.62:
                reject_logs.append(f"hunt_reject_huge:{hid}->{sem}(area={area_frac:.2f})")
                continue

            bx0 = rx0 + (nx0 / 1000.0) * rw
            by0 = ry0 + (ny0 / 1000.0) * rh
            bx1 = rx0 + (nx1 / 1000.0) * rw
            by1 = ry0 + (ny1 / 1000.0) * rh
            bw, bh = max(8.0, bx1 - bx0), max(8.0, by1 - by0)

            if sem == "steel_column" and max(bw, bh) > 130.0:
                reject_logs.append(f"hunt_reject_span:{hid}->steel_column({bw:.0f}x{bh:.0f})")
                continue

            # For steel_column, skip boxes overlapping already-labeled concrete_column sections!
            if sem == "steel_column":
                cc_hits = sum(
                    1
                    for p in prims
                    if not p.get("deleted")
                    and (p.get("semantic") or "") == "concrete_column"
                    and bx0 - 8.0 <= 0.5 * (p["bbox"][0] + p["bbox"][2]) <= bx1 + 8.0
                    and by0 - 8.0 <= 0.5 * (p["bbox"][1] + p["bbox"][3]) <= by1 + 8.0
                )
                if cc_hits >= 2:
                    reject_logs.append(f"hunt_skip_cc_overlap:{hid}->steel_column(cc={cc_hits})")
                    continue

            # For table, reject boxes directly sitting on top of already-confirmed beds (prevents bedroom twin-bed confusion!)
            if sem == "table":
                bed_hits = sum(
                    1
                    for p in prims
                    if not p.get("deleted")
                    and (p.get("semantic") or "") == "bed"
                    and bx0 - 4.0 <= 0.5 * (p["bbox"][0] + p["bbox"][2]) <= bx1 + 4.0
                    and by0 - 4.0 <= 0.5 * (p["bbox"][1] + p["bbox"][3]) <= by1 + 4.0
                )
                if bed_hits >= 4:
                    reject_logs.append(f"hunt_skip_bed_overlap:{hid}->table(beds={bed_hits})")
                    continue
            # Compact fixture symbols (shower heads, shaft holes, urinals) allow 10..18px quantization tolerance,
            # while furniture boxes (table/sofa/chair) stay tight (6..12px) with per-axis span caps so tall walls don't bleed in!
            if sem in ("other_plumbing_fixture", "opening", "urinal", "sink", "fire_hydrant", "steel_column"):
                pad_c = max(10.0, min(18.0, 0.20 * min(bw, bh)))
            else:
                pad_c = max(6.0, min(12.0, 0.14 * min(bw, bh)))
            max_span_cap = min(320.0, max(bw, bh) * 1.35 + 20.0)
            if sem == "opening":
                max_span_cap = min(380.0, math.hypot(bw, bh) * 1.35 + 24.0)
            elif sem == "steel_column":
                max_span_cap = 95.0
            elif sem == "other_plumbing_fixture":
                max_span_cap = min(220.0, max(bw, bh) * 1.45 + 22.0)
            wall_override_cap = min(260.0, max(bw, bh) * 1.40 + 22.0)
            if sem in ("urinal", "sink", "other_plumbing_fixture"):
                wall_override_cap = min(wall_override_cap, 125.0)
            is_reception_table = sem == "table" and bool(re.search(r"(服务台|前台)", trig_joined))
            if is_reception_table:
                max_span_cap = max(max_span_cap, 380.0)
                wall_override_cap = max(wall_override_cap, 380.0)
            max_pw_cap = max(bw * 1.35 + 16.0, 88.0) if sem in ("table", "sofa") else (bw * 1.45 + 22.0)
            max_ph_cap = max(bh * 1.35 + 16.0, 88.0) if sem in ("table", "sofa") else (bh * 1.45 + 22.0)

            matched: list[dict[str, Any]] = []
            for p in prims:
                if p.get("deleted"):
                    continue
                pid = p["id"]
                if pid in already_prim_labels:
                    continue
                cur_s = (p.get("semantic") or "").strip()
                if cur_s in CORE_NO_HUNT_OVERWRITE:
                    continue
                if cur_s and cur_s not in ("annotation", "wall"):
                    continue
                px0, py0, px1, py1 = p["bbox"]
                pcx, pcy = 0.5 * (px0 + px1), 0.5 * (py0 + py1)
                pw_p, ph_p = px1 - px0, py1 - py0
                pspan = max(pw_p, ph_p)
                center_in = (bx0 - pad_c <= pcx <= bx1 + pad_c) and (by0 - pad_c <= pcy <= by1 + pad_c)
                if not center_in:
                    # Reception desks (`服务台`/`前台`) can have a long counter front extending past a tight VLM box!
                    if not (
                        is_reception_table
                        and p["type"] == "line"
                        and pspan <= max_span_cap
                        and px0 <= bx1 + pad_c and px1 >= bx0 - pad_c
                        and py0 <= by1 + pad_c and py1 >= by0 - pad_c
                        and (
                            (ph_p <= 12.0 and (min(px1, bx1 + pad_c) - max(px0, bx0 - pad_c)) >= 0.35 * min(pw_p, bw))
                            or (pw_p <= 12.0 and (min(py1, by1 + pad_c) - max(py0, by0 - pad_c)) >= 0.35 * min(ph_p, bh))
                        )
                    ):
                        continue
                else:
                    if pspan > max_span_cap or ((not is_reception_table) and (pw_p > max_pw_cap or ph_p > max_ph_cap)):
                        continue
                if p["type"] == "line":
                    L = float(p.get("length", 0.0))
                    if L > max_span_cap:
                        continue
                    if cur_s == "wall":
                        if sem not in HUNT_WALL_OVERRIDE_CLASSES or L > wall_override_cap:
                            continue
                elif cur_s == "wall":
                    continue
                matched.append(p)

            # Record high-confidence VLM box as a visual self-template seed even if primitives inside
            # were already labeled by offline heuristics (e.g. a few chairs/urinals already found),
            # so Post-VLM P0 Self-Template Mining can propagate the exact CAD block across the whole plan!
            if sem in ("chair", "sofa", "urinal", "other_plumbing_fixture", "steel_column"):
                if 10.0 <= max(bw, bh) <= 215.0:
                    per_sem_boxes[sem].append([bx0, by0, bx1, by1])

            if sem == "table":
                # Guard against reception/table Hunt boxes stealing long structural perimeter walls or window-jamb ticks!
                filtered_table: list[dict[str, Any]] = []
                for p in matched:
                    if (p.get("semantic") or "") == "wall":
                        # Only override inner worktop/countertop bars; never short <=12px window jambs or long >120px perimeter walls
                        L_w = float(p.get("length", 0.0))
                        if L_w < 14.0 or (not is_reception_table and L_w > 120.0):
                            continue
                        # Reject wall segments directly flanking a 'glass' window track
                        px0, py0, px1, py1 = p["bbox"]
                        near_glass = any(
                            not gp.get("deleted")
                            and gp.get("semantic") == "glass"
                            and gp["bbox"][2] >= px0 - 6.0 and gp["bbox"][0] <= px1 + 6.0
                            and gp["bbox"][3] >= py0 - 6.0 and gp["bbox"][1] <= py1 + 6.0
                            for gp in prims
                        )
                        if near_glass:
                            continue
                    filtered_table.append(p)
                matched = filtered_table
            if len(matched) < 1:
                reject_logs.append(f"hunt_empty:{hid}->{sem}(n=0)")
                continue

            # Extra geometric sanity for 'opening': require diagonal cross/slash OR compact box near shaft keyword
            if sem == "opening":
                has_diag = any(
                    p["type"] == "line"
                    and float(p.get("length", 0.0)) >= 8.0
                    and (12.0 <= _line_angle_deg(p) <= 78.0 or 102.0 <= _line_angle_deg(p) <= 168.0)
                    for p in matched
                )
                has_shaft_kw = bool(OCR_CORROBORATION_PATTERNS["opening"].search(trig_joined))
                if not has_diag and not (has_shaft_kw and max(bw, bh) <= 160.0):
                    reject_logs.append(f"hunt_geom_reject:{hid}->opening(n={len(matched)})")
                    continue

            for p in matched:
                per_sem_pids[sem].add(p["id"])
            mx0 = min(float(p["bbox"][0]) for p in matched)
            my0 = min(float(p["bbox"][1]) for p in matched)
            mx1 = max(float(p["bbox"][2]) for p in matched)
            my1 = max(float(p["bbox"][3]) for p in matched)
            if not (sem == "table" and is_reception_table):
                per_sem_boxes[sem].append([mx0, my0, mx1, my1])
            per_sem_logs[sem].append(
                f"hunt_hit:{hid}->{sem}(n={len(matched)},box={[int(bx0),int(by0),int(bx1),int(by1)]})"
            )

    out_labels: dict[int, str] = {}
    out_logs: list[str] = list(reject_logs)
    out_hit_boxes: dict[str, list[list[float]]] = {}
    for sem, pids in per_sem_pids.items():
        # Compact OCR-corroborated symbol classes (opening, table, steel_column, fire_hydrant)
        # can legitimately have 2 primitives (e.g. two 1-circle round tables or a 2-4 line reserved hole)
        min_tot = 2 if (sem in confirmed_classes or sem in ("opening", "table", "steel_column", "fire_hydrant")) else 3
        if len(pids) < min_tot:
            out_logs.append(f"hunt_skip_tiny_new:{sem}(n={len(pids)}<{min_tot})")
            continue
        for pid in pids:
            out_labels[pid] = sem
        out_hit_boxes[sem] = list(per_sem_boxes[sem])
        out_logs.extend(per_sem_logs[sem])
    # Also pass high-confidence VLM boxes for already-confirmed classes whose local prims were already labeled!
    for sem, hboxes in per_sem_boxes.items():
        if sem in confirmed_classes and sem not in out_hit_boxes and hboxes:
            out_hit_boxes[sem] = list(hboxes)
    return out_labels, out_logs, out_hit_boxes


def _cluster_geom_signature(cl_prims: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Compute a compact rotation-invariant geometric descriptor for prototype propagation."""
    if not cl_prims:
        return None
    xs = [v for p in cl_prims for v in (float(p["bbox"][0]), float(p["bbox"][2]))]
    ys = [v for p in cl_prims for v in (float(p["bbox"][1]), float(p["bbox"][3]))]
    bw, bh = max(xs) - min(xs), max(ys) - min(ys)
    short_s, long_s = min(bw, bh), max(bw, bh)
    n_arc = sum(1 for p in cl_prims if p["type"] == "arc")
    n_cir = sum(1 for p in cl_prims if p["type"] == "circle")
    line_lens = [float(p.get("length", 0.0)) for p in cl_prims if p["type"] == "line"]
    has_diag = any(
        p["type"] == "line"
        and float(p.get("length", 0.0)) >= 8.0
        and (12.0 <= _line_angle_deg(p) <= 78.0 or 102.0 <= _line_angle_deg(p) <= 168.0)
        for p in cl_prims
    )
    mean_len = float(np.mean(line_lens)) if line_lens else 0.0
    return {
        "count": len(cl_prims),
        "short_side": short_s,
        "long_side": long_s,
        "has_arcs": n_arc > 0,
        "has_circles": n_cir > 0,
        "has_diag": has_diag,
        "mean_len": mean_len,
    }


def _propagate_vlm_prototypes(
    *,
    prototypes: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
    prim_by_id: dict[int, dict[str, Any]],
    audited_cids: set[str],
    cluster_labels: dict[str, str],
    prim_labels: dict[int, str],
) -> tuple[int, list[str]]:
    """Propagate VLM high-confidence compact cluster prototypes to geometrically identical unaudited clusters.

    Zero extra API calls, zero new-class risk (only propagates already-confirmed classes).
    """
    if not prototypes:
        return 0, []
    prop_count = 0
    logs: list[str] = []
    for cl in clusters:
        cid = cl["id"]
        if cid in audited_cids or cid in cluster_labels:
            continue
        if not (cid.startswith("C") and cid[1:].isdigit()):
            continue
        if (cl.get("semantic") or "").strip():
            continue
        cl_prims = [
            prim_by_id[pid]
            for pid in cl.get("prim_ids", [])
            if pid in prim_by_id and not prim_by_id[pid].get("deleted") and pid not in prim_labels
        ]
        if not (3 <= len(cl_prims) <= 32):
            continue
        sig = _cluster_geom_signature(cl_prims)
        if sig is None or sig["long_side"] > 260.0 or sig["short_side"] < 5.0:
            continue

        matched_proto = None
        for proto in prototypes:
            ps = proto["sig"]
            if (
                sig["has_arcs"] != ps["has_arcs"]
                or sig["has_circles"] != ps["has_circles"]
                or sig["has_diag"] != ps["has_diag"]
            ):
                continue
            if abs(sig["count"] - ps["count"]) > max(2, int(round(0.25 * ps["count"]))):
                continue
            if abs(sig["short_side"] - ps["short_side"]) > max(6.0, 0.18 * ps["short_side"]):
                continue
            if abs(sig["long_side"] - ps["long_side"]) > max(8.0, 0.18 * ps["long_side"]):
                continue
            if ps["mean_len"] > 0 and abs(sig["mean_len"] - ps["mean_len"]) > max(4.0, 0.22 * ps["mean_len"]):
                continue
            matched_proto = proto
            break

        if matched_proto is None:
            continue
        sem = matched_proto["semantic"]
        filt_pids = _filter_cluster_prims_for_semantic(sem, cl_prims)
        if len(filt_pids) < max(3, int(round(0.70 * len(cl_prims)))):
            continue
        if len(filt_pids) == len(cl_prims):
            cluster_labels[cid] = sem
        else:
            for pid in filt_pids:
                prim_labels[pid] = sem
        prop_count += 1
        logs.append(f"proto_prop:{cid}->{sem}(from={matched_proto['cid']},n={len(filt_pids)})")
    return prop_count, logs


def _merge_pass1_edits(
    *,
    gate_res: dict[str, Any] | None,
    sheet_results: list[tuple[dict[str, Any], dict[str, Any] | None]],
    hunt_results: list[tuple[dict[str, Any], dict[str, Any] | None]] | None = None,
    ocr_res: dict[str, Any] | None,
    audit_packet: dict[str, Any],
    clusters: list[dict[str, Any]],
    prims: list[dict[str, Any]],
    review_item_map: dict[str, dict[str, Any]],
    enable_prototype_propagation: bool = True,
) -> dict[str, Any]:
    """Deterministically fuse Pass 1 VLM outputs with strict anti-FP, Hunt projection, and prototype propagation."""
    class_summary_map = {
        cs["semantic"]: cs for cs in (audit_packet.get("class_summaries") or []) if cs.get("semantic")
    }
    auto_classes = set(class_summary_map.keys())
    cl_by_id = {c["id"]: c for c in clusters}
    prim_by_id = {p["id"]: p for p in prims}
    dtype = str(audit_packet.get("drawing_type") or "architectural").lower()
    subtype = str(audit_packet.get("drawing_subtype") or "").lower()
    kw_global_joined = " ".join(str(x) for x in (audit_packet.get("ocr_keywords") or []))

    drop_classes: list[str] = []
    dropped_set: set[str] = set()
    reclassify_classes: dict[str, str] = {}
    cluster_labels: dict[str, str] = {}
    prim_labels: dict[int, str] = {}
    box_labels: list[dict[str, Any]] = []
    text_edits: list[dict[str, Any]] = []
    decisions_log: list[str] = []

    expected_classes: set[str] = set()
    dtype_flipped = False
    if isinstance(gate_res, dict):
        orig_dtype = audit_packet.get("drawing_type")
        conf_dtype = (gate_res.get("drawing_type_confirmed") or "").strip().lower()
        if orig_dtype and conf_dtype in ("architectural", "structural") and conf_dtype != orig_dtype:
            dtype_flipped = True
            dtype = conf_dtype
            decisions_log.append(f"gatekeeper_dtype_flip:{orig_dtype}->{conf_dtype}")

        for ec in gate_res.get("expected_present_classes") or []:
            if isinstance(ec, str) and ec.strip() in TARGET_SEMANTICS:
                expected_classes.add(ec.strip())

        # 1. Process drop_classes with unified protection guard
        for item in gate_res.get("drop_classes") or []:
            if isinstance(item, str):
                sem, conf, reason = item.strip(), "high", ""
            elif isinstance(item, dict):
                sem = str(item.get("semantic") or "").strip()
                conf = str(item.get("confidence") or "medium").strip().lower()
                reason = str(item.get("reason") or "")
            else:
                continue
            if sem not in auto_classes:
                continue
            cs = class_summary_map[sem]
            risk = str(cs.get("risk", "medium")).lower()
            pcnt = int(cs.get("prim_count", 0))
            mconf = float(cs.get("mean_conf", 0.75))
            is_prot, prot_tag = _is_protected_auto_class(sem, cs, audit_packet, dtype_flipped)
            if is_prot:
                decisions_log.append(prot_tag)
                continue
            if (conf == "high" and (dtype_flipped or risk == "high" or mconf < 0.78)) or (conf == "medium" and risk == "high"):
                drop_classes.append(sem)
                dropped_set.add(sem)
                decisions_log.append(f"drop:{sem}({conf},risk={risk},n={pcnt}):{reason[:60]}")

        # 2. Process whole-class reclassifications (WITH IDENTICAL fixture/steel/core protection!)
        for item in gate_res.get("reclassify_classes") or []:
            if not isinstance(item, dict):
                continue
            old_s = str(item.get("from") or "").strip()
            new_s = str(item.get("to") or "").strip()
            conf = str(item.get("confidence") or "medium").strip().lower()
            if old_s in auto_classes and old_s not in dropped_set and (new_s in VALID_SEMANTICS or new_s == ""):
                cs = class_summary_map[old_s]
                risk = str(cs.get("risk", "medium")).lower()
                pcnt = int(cs.get("prim_count", 0))
                mconf = float(cs.get("mean_conf", 0.75))
                is_prot, prot_tag = _is_protected_auto_class(old_s, cs, audit_packet, dtype_flipped)
                if is_prot:
                    decisions_log.append(f"protect_reclass:{old_s}->{new_s}({prot_tag})")
                    continue
                # Never whole-class reclassify an architectural fixture into envelope/structural (e.g. bathtub -> glass/wall)!
                if (not dtype_flipped) and (old_s in FIXTURE_AND_FURNITURE_CLASSES) and (new_s in ENVELOPE_AND_STRUCT_CLASSES):
                    decisions_log.append(f"protect_fixture_reclass:{old_s}->{new_s}(n={pcnt})")
                    continue
                if conf == "high" and old_s != new_s and (dtype_flipped or risk == "high" or mconf < 0.78):
                    reclassify_classes[old_s] = new_s
                    decisions_log.append(f"reclass:{old_s}->{new_s}")

        # 3. Process Gatekeeper macro cluster_labels (ONLY for unlabeled macro clusters like C_long_unlabeled)
        for item in gate_res.get("cluster_labels") or []:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("id") or "").strip()
            sem = str(item.get("semantic") or "").strip()
            conf = str(item.get("confidence") or "medium").strip().lower()
            if cid not in cl_by_id:
                continue
            if sem and sem not in VALID_SEMANTICS:
                continue
            cur_cl_sem = (cl_by_id[cid].get("semantic") or "").strip()
            if cur_cl_sem:
                continue
            if conf == "high" and (sem in ("", "annotation") or sem in auto_classes):
                cluster_labels[cid] = sem
                decisions_log.append(f"gate_cl:{cid}->{sem}")

    # Confirmed classes ALREADY in predictions after gatekeeper (zero Macro-F1 denominator risk)
    confirmed_auto_classes = (auto_classes - dropped_set) | set(
        v for v in reclassify_classes.values() if v in TARGET_SEMANTICS
    )

    # 4. Two-pass Contact-Sheet processing (pass 4a gathers valid votes for Multi-Cell Consensus; pass 4b applies)
    audited_cids: set[str] = set()
    staged_sheet_votes: list[dict[str, Any]] = []
    high_conf_vote_cids_by_sem: dict[str, set[str]] = collections.defaultdict(set)

    for sheet, s_res in sheet_results:
        for c in sheet["clusters"]:
            audited_cids.add(c["id"])
        if not isinstance(s_res, dict):
            continue
        sheet_cl_map = {c["id"]: c for c in sheet["clusters"]}
        for dec in s_res.get("cluster_decisions") or []:
            if not isinstance(dec, dict):
                continue
            cid = str(dec.get("id") or "").strip()
            if cid not in sheet_cl_map or cid not in cl_by_id:
                continue
            sem = str(dec.get("semantic") or "").strip()
            conf = str(dec.get("confidence") or "low").strip().lower()
            if sem and sem not in VALID_SEMANTICS:
                continue

            cl = sheet_cl_map[cid]
            cur_sem = (cl.get("current_semantic") or "").strip()
            cnt = int(cl.get("count", len(cl.get("prim_ids", []))))
            hints = cl.get("top3_hints") or []
            hint_sems = {
                (h.get("semantic") if isinstance(h, dict) else str(h).split("(")[0])
                for h in hints
            }

            if sem in ("", "annotation"):
                if cur_sem and conf == "high":
                    cluster_labels[cid] = sem
                    decisions_log.append(f"sheet_clear:{cid}({cur_sem}->{sem})")
                continue

            if not _is_class_compatible_with_drawing(sem, dtype, subtype):
                decisions_log.append(f"sheet_skip_domain:{cid}->{sem}({dtype})")
                continue

            cl_prims = [
                prim_by_id[pid]
                for pid in cl_by_id[cid].get("prim_ids", [])
                if pid in prim_by_id and not prim_by_id[pid].get("deleted")
            ]
            filt_pids = _filter_cluster_prims_for_semantic(sem, cl_prims)
            if not filt_pids:
                decisions_log.append(f"sheet_geom_reject:{cid}->{sem}(n={cnt})")
                continue

            if sem == "wall":
                if sem in class_summary_map and int(class_summary_map[sem].get("prim_count", 0)) >= 80:
                    decisions_log.append(f"sheet_skip_saturated_wall:{cid}->wall(n={cnt})")
                    continue
                if cnt >= 14 and conf != "high":
                    decisions_log.append(f"sheet_skip_bulk_med:{cid}->wall(n={cnt})")
                    continue
            if sem == "concrete_column" and sem in class_summary_map:
                cs_cc = class_summary_map[sem]
                if (int(cs_cc.get("prim_count", 0)) <= 6 and float(cs_cc.get("mean_conf", 0.0)) >= 0.90) or (
                    conf != "high" and len(filt_pids) < 2
                ):
                    decisions_log.append(f"sheet_skip_grid_col_pollute:{cid}->concrete_column(n={len(filt_pids)})")
                    continue
            if sem in ("chair", "toilet", "squat_toilet", "sink", "bathtub", "bed", "urinal") and sem in class_summary_map and conf != "high":
                decisions_log.append(f"sheet_skip_known_fixture_med:{cid}->{sem}(n={cnt})")
                continue
            if sem == "concrete_beam" and sem in class_summary_map and int(class_summary_map[sem].get("prim_count", 0)) >= 100 and conf != "high":
                decisions_log.append(f"sheet_skip_saturated_beam_med:{cid}->concrete_beam(n={cnt})")
                continue
            if sem in ("single_leaf_door", "double_leaf_door", "unequal_leaf_double_door") and conf != "high":
                decisions_log.append(f"sheet_skip_door_med:{cid}->{sem}(n={cnt})")
                continue
            if sem in ("stairs", "elevator") and cnt < 8 and conf != "high":
                decisions_log.append(f"sheet_skip_small_struct_med:{cid}->{sem}(n={cnt})")
                continue
            if sem == "rebar" and sem in class_summary_map:
                cs_rb = class_summary_map[sem]
                if (
                    int(cs_rb.get("prim_count", 0)) >= 15
                    and float(cs_rb.get("mean_conf", 0.0)) >= 0.80
                    and not (conf == "high" and sem in hint_sems)
                ):
                    decisions_log.append(f"sheet_skip_saturated_rebar:{cid}(n={cnt})")
                    continue

            staged_sheet_votes.append(
                {
                    "cid": cid,
                    "sem": sem,
                    "conf": conf,
                    "cl": cl,
                    "cl_prims": cl_prims,
                    "filt_pids": filt_pids,
                    "hint_sems": hint_sems,
                    "cnt": cnt,
                }
            )
            if conf == "high" and len(filt_pids) >= 3:
                high_conf_vote_cids_by_sem[sem].add(cid)

    prototypes: list[dict[str, Any]] = []
    sheet_accepted_classes: set[str] = set()
    for v in staged_sheet_votes:
        cid = v["cid"]
        sem = v["sem"]
        conf = v["conf"]
        cl = v["cl"]
        cl_prims = v["cl_prims"]
        filt_pids = v["filt_pids"]
        hint_sems = v["hint_sems"]
        cnt = v["cnt"]

        # Check local OCR corroboration (and global technical callout for rebar/steel_column)
        nt_joined = " ".join(str(x) for x in (cl.get("near_texts") or []))
        ocr_pat = OCR_CORROBORATION_PATTERNS.get(sem)
        local_ocr_ok = bool(ocr_pat and ocr_pat.search(nt_joined))
        if not local_ocr_ok and sem in ("rebar", "steel_column") and ocr_pat and ocr_pat.search(kw_global_joined):
            local_ocr_ok = True
        multi_cell_ok = len(high_conf_vote_cids_by_sem.get(sem, set())) >= 2

        accepted = False
        tag = ""
        if sem in dropped_set:
            if conf == "high" and sem in hint_sems and cnt >= 4:
                accepted = True
                tag = f"sheet_override_drop:{cid}->{sem}"
        elif sem in confirmed_auto_classes:
            if conf in ("high", "medium"):
                accepted = True
                tag = f"sheet_known:{cid}->{sem}({conf},kept={len(filt_pids)}/{len(cl_prims)})"
        else:
            # Brand-new class not predicted offline -> strict DOUBLE-CONFIRMATION gate:
            # (a) HIGH conf + (>=3 prims) + ANY of {offline hint, Gatekeeper expected, local OCR domain match, >=2 high-conf cells}
            # (b) MEDIUM conf + offline hint + (>=4 prims)
            double_confirmed = (sem in hint_sems) or (sem in expected_classes) or local_ocr_ok or multi_cell_ok
            if (conf == "high" and double_confirmed and len(filt_pids) >= 3) or (
                conf == "medium" and sem in hint_sems and len(filt_pids) >= 4
            ):
                accepted = True
                tag = (
                    f"sheet_new:{cid}->{sem}({conf},hint={sem in hint_sems},"
                    f"exp={sem in expected_classes},ocr={local_ocr_ok},mc={multi_cell_ok},"
                    f"kept={len(filt_pids)}/{len(cl_prims)})"
                )

        if accepted:
            sheet_accepted_classes.add(sem)
            if len(filt_pids) == len(cl_prims):
                cluster_labels[cid] = sem
            else:
                for pid in filt_pids:
                    prim_labels[pid] = sem
            decisions_log.append(tag)

            # Register clean high-confidence compact cluster as a geometric prototype!
            if (
                enable_prototype_propagation
                and conf == "high"
                and sem in PROPAGATABLE_CLASSES
                and 3 <= len(filt_pids) <= 28
            ):
                kept_prims = [prim_by_id[pid] for pid in filt_pids if pid in prim_by_id]
                sig = _cluster_geom_signature(kept_prims)
                if sig is not None and 5.0 <= sig["short_side"] and sig["long_side"] <= 240.0:
                    prototypes.append({"cid": cid, "semantic": sem, "sig": sig})

    # 4b. Geometric Prototype Propagation onto geometrically near-identical unaudited clusters
    prototypes_propagated = 0
    if enable_prototype_propagation and prototypes:
        prototypes_propagated, prop_logs = _propagate_vlm_prototypes(
            prototypes=prototypes,
            clusters=clusters,
            prim_by_id=prim_by_id,
            audited_cids=audited_cids,
            cluster_labels=cluster_labels,
            prim_labels=prim_labels,
        )
        decisions_log.extend(prop_logs)

    # 4c. Targeted Keyword-Triggered Room/Zone Hunt projection (strict containment + wall-override guard)
    hunt_prims_added = 0
    if hunt_results:
        # Build effective already-assigned prim map (cluster_labels + prim_labels) so Hunt doesn't overwrite Contact-Sheet wins
        already_assigned = dict(prim_labels)
        for cid, sem in cluster_labels.items():
            if cid in cl_by_id:
                for pid in cl_by_id[cid].get("prim_ids", []):
                    already_assigned[pid] = sem
        hunt_labels, hunt_logs, hunt_hit_boxes = _project_hunt_boxes_to_prims(
            hunt_results=hunt_results,
            prims=prims,
            audit_packet=audit_packet,
            confirmed_classes=confirmed_auto_classes | sheet_accepted_classes,
            dropped_set=dropped_set,
            already_prim_labels=already_assigned,
        )
        for pid, sem in hunt_labels.items():
            prim_labels[pid] = sem
        hunt_prims_added = len(hunt_labels)
        decisions_log.extend(hunt_logs)
    else:
        hunt_hit_boxes = {}

    # Collect high-confidence VLM seed boxes (from Hunt hits + Contact-Sheet prototypes) for Post-VLM P0 Self-Template Mining
    vlm_seed_boxes_by_sem: dict[str, list[list[float]]] = collections.defaultdict(list)
    for sem_h, hboxes in hunt_hit_boxes.items():
        vlm_seed_boxes_by_sem[sem_h].extend(hboxes)
    for proto in prototypes:
        cid_p = proto["cid"]
        sem_p = proto["semantic"]
        if cid_p in cl_by_id:
            cb = cl_by_id[cid_p].get("bbox")
            if isinstance(cb, (list, tuple)) and len(cb) == 4:
                vlm_seed_boxes_by_sem[sem_p].append([float(v) for v in cb])

    # 5. Process OCR Auditor edits with strict guardrails
    is_dense_tiny_text = bool(dtype == "structural" and len(review_item_map) >= 30)
    if isinstance(ocr_res, dict):
        for ed in ocr_res.get("text_edits") or []:
            if not isinstance(ed, dict):
                continue
            act = str(ed.get("action") or "").strip().lower()
            tid = str(ed.get("id") or "").strip()
            conf = str(ed.get("confidence") or "medium").strip().lower()
            if tid not in review_item_map:
                continue
            orig_item = review_item_map[tid]
            orig_txt = str(orig_item.get("text") or "")
            orig_sc = float(orig_item.get("score") or 0.0)

            if act == "delete":
                is_punct_junk = bool(orig_txt) and not any(ch.isalnum() or ("\u4e00" <= ch <= "\u9fff") for ch in orig_txt)
                if is_dense_tiny_text and not is_punct_junk:
                    # On dense tiny structural beam/rebar plans, protect real structural codes from aggressive deletion!
                    if re.search(r"(@\d|KL|WKL|LL|JL|GZ|KZ|GL|\d{3}\s*[x×X]\s*\d{3}|[2-9][ABCΦ]\d)", orig_txt, re.I):
                        continue
                    max_del_sc = 0.72
                else:
                    max_del_sc = 0.88 if is_punct_junk else 0.82
                if conf == "high" and orig_sc < max_del_sc:
                    text_edits.append({"action": "delete", "id": tid})
                    decisions_log.append(f"ocr_del:{tid}('{orig_txt}',{orig_sc:.2f})")
            elif act == "update":
                new_txt = str(ed.get("text") or "").strip()
                if not new_txt or new_txt == orig_txt:
                    continue
                if len(new_txt) > max(len(orig_txt) * 2 + 4, 14):
                    continue  # Reject hallucinated prose
                if conf == "high" and orig_sc < 0.86:
                    text_edits.append({"action": "update", "id": tid, "text": new_txt})
                    decisions_log.append(f"ocr_upd:{tid}('{orig_txt}'->'{new_txt}')")

    return {
        "drop_classes": sorted(set(drop_classes)),
        "reclassify_classes": reclassify_classes,
        "cluster_labels": cluster_labels,
        "prim_labels": prim_labels,
        "box_labels": box_labels,
        "text_edits": text_edits,
        "decisions_log": decisions_log,
        "prototypes_propagated": prototypes_propagated,
        "hunt_prims_added": hunt_prims_added,
        "vlm_seed_boxes_by_sem": dict(vlm_seed_boxes_by_sem),
    }


def run_vlm_audit(
    *,
    work_dir: Path,
    gray: np.ndarray,
    prims: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
    texts: list[dict[str, Any]],
    geo_meta: dict[str, Any],
    tmask: np.ndarray | None = None,
    audit_packet: dict[str, Any] | None = None,
    ocr_review_path: Path | None = None,
    ocr_review_items: list[dict[str, Any]] | None = None,
    config: VLMConfig | None = None,
    client: VLMClient | None = None,
) -> dict[str, Any]:
    """Run Pass 1 Fixed-Budget Parallel VLM Audit (Gatekeeper + Contact Sheets + Targeted Hunt + OCR)."""
    t0 = time.time()
    cfg = client.config if client is not None else config or resolve_vlm_config()
    work_dir.mkdir(parents=True, exist_ok=True)

    packet = audit_packet or build_fallback_audit_packet(prims, clusters, texts, geo_meta)
    dtype = str(packet.get("drawing_type") or geo_meta.get("drawing_type") or "architectural")
    subtype = str(packet.get("drawing_subtype") or geo_meta.get("drawing_subtype") or "")

    # 1. Prepare visual inputs deterministically on CPU (<0.4s)
    orig_overview_p = work_dir / "vlm_orig_overview.png"
    render_original_with_grid(gray, orig_overview_p, max_w=1600, max_h=1050)

    init_sem_p = work_dir / "init_semantics.png"
    if not init_sem_p.is_file():
        render_semantic_overview(gray, prims, init_sem_p, max_w=1600, max_h=1000)

    selected_clusters = _select_clusters_for_contact_sheets(
        clusters, packet, max_clusters=cfg.max_sheets * cfg.cells_per_sheet
    )
    sheets = render_cluster_contact_sheets(
        gray,
        prims,
        selected_clusters,
        work_dir,
        cells_per_sheet=cfg.cells_per_sheet,
        cols=2,
    )

    hunt_regions = _build_keyword_hunt_regions(
        gray=gray,
        prims=prims,
        clusters=clusters,
        texts=texts,
        audit_packet=packet,
        work_dir=work_dir,
        max_regions=cfg.max_hunt_regions,
    )

    # Resolve OCR review montage items
    rev_path = ocr_review_path if (ocr_review_path and ocr_review_path.is_file()) else (work_dir / "ocr_review.png")
    has_ocr_review = rev_path.is_file()
    rev_items: list[dict[str, Any]] = []
    if has_ocr_review:
        if ocr_review_items:
            rev_items = list(ocr_review_items)
        else:
            rev_items = sorted([t for t in texts if not t.get("deleted") and float(t.get("score", 1.0)) < 0.86], key=lambda x: x["score"])[:36]
        if not rev_items:
            has_ocr_review = False
    rev_item_map = {t["id"]: t for t in rev_items}

    confirmed_classes = [cs["semantic"] for cs in (packet.get("class_summaries") or []) if cs.get("semantic")]
    ocr_keywords = packet.get("ocr_keywords") or []

    # 2. Fire ALL Pass 1 VLM calls concurrently (Gatekeeper + Sheets + Targeted Hunts + OCR)!
    client = client if client is not None else VLMClient(cfg)
    calls_telemetry: list[dict[str, Any]] = []
    gate_res: dict[str, Any] | None = None
    sheet_results: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    hunt_results: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    ocr_res: dict[str, Any] | None = None

    n_tasks = 1 + len(sheets) + len(hunt_regions) + (1 if has_ocr_review else 0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(cfg.max_workers, max(1, n_tasks))) as pool:
        fut_gate = pool.submit(_run_global_gatekeeper, client, orig_overview_p, init_sem_p, packet, clusters)
        fut_sheets = [
            (sh, pool.submit(_run_contact_sheet_auditor, client, sh, dtype, subtype, confirmed_classes, ocr_keywords))
            for sh in sheets
        ]
        fut_hunts = [
            (hr, pool.submit(_run_targeted_hunt_auditor, client, hr, dtype, subtype, confirmed_classes))
            for hr in hunt_regions
        ]
        fut_ocr = (
            pool.submit(_run_ocr_auditor, client, rev_path, rev_items, dtype) if has_ocr_review else None
        )

        gate_res, gate_tel = fut_gate.result()
        calls_telemetry.append(gate_tel)

        for sh, fut in fut_sheets:
            s_res, s_tel = fut.result()
            calls_telemetry.append(s_tel)
            sheet_results.append((sh, s_res))

        for hr, fut in fut_hunts:
            h_res, h_tel = fut.result()
            calls_telemetry.append(h_tel)
            hunt_results.append((hr, h_res))

        if fut_ocr is not None:
            ocr_res, ocr_tel = fut_ocr.result()
            calls_telemetry.append(ocr_tel)

    # 3. Merge edits with anti-FP safety gates + Prototype Propagation + Hunt Projection
    edits = _merge_pass1_edits(
        gate_res=gate_res,
        sheet_results=sheet_results,
        hunt_results=hunt_results,
        ocr_res=ocr_res,
        audit_packet=packet,
        clusters=clusters,
        prims=prims,
        review_item_map=rev_item_map,
        enable_prototype_propagation=cfg.enable_prototype_propagation,
    )

    # 3b. Post-VLM P0 Intra-Drawing Self-Template Mining:
    #     Propagates VLM-confirmed compact instances (e.g. urinals, showerheads, tufted sofas, chairs,
    #     tables, steel columns) across the entire drawing via D4-invariant line-stripped NCC with ZERO new-class risk!
    vlm_self_tmpl_added = 0
    vlm_seed_boxes = edits.pop("vlm_seed_boxes_by_sem", {}) or {}
    if vlm_seed_boxes:
        try:
            from self_template import BLOCK_MINING_SPECS, mine_self_templates

            # Construct post-Pass-1 effective label map without mutating `prims` yet
            drop_s = set(edits.get("drop_classes") or [])
            recls_m = dict(edits.get("reclassify_classes") or {})
            cl_map_tmp = {c["id"]: c for c in clusters}
            eff_labels: dict[int, str] = {}
            for p in prims:
                if p.get("deleted"):
                    continue
                s = (p.get("semantic") or "").strip()
                if s in drop_s:
                    s = ""
                elif s in recls_m:
                    s = recls_m[s]
                if s:
                    eff_labels[p["id"]] = s
            for cid_e, sem_e in (edits.get("cluster_labels") or {}).items():
                if cid_e in cl_map_tmp:
                    for pid_e in cl_map_tmp[cid_e].get("prim_ids", []):
                        eff_labels[pid_e] = sem_e
            for pid_e, sem_e in (edits.get("prim_labels") or {}).items():
                eff_labels[int(pid_e)] = sem_e

            env_raw = geo_meta.get("envelope")
            if isinstance(env_raw, (list, tuple)) and len(env_raw) == 4:
                env_t = (float(env_raw[0]), float(env_raw[1]), float(env_raw[2]), float(env_raw[3]))
            else:
                H_g, W_g = gray.shape[:2]
                env_t = (0.0, 0.0, float(W_g), float(H_g))

            target_vlm_sems = {s for s in vlm_seed_boxes if s in BLOCK_MINING_SPECS}
            if target_vlm_sems:
                st_labels, st_logs = mine_self_templates(
                    gray,
                    tmask,
                    prims,
                    eff_labels,
                    env_t,
                    seed_boxes_by_sem=vlm_seed_boxes,
                    target_classes=target_vlm_sems,
                    max_templates_per_class=4,
                )
                if st_labels:
                    pl_dict = edits.setdefault("prim_labels", {})
                    for pid_s, sem_s in st_labels.items():
                        pl_dict[pid_s] = sem_s
                    vlm_self_tmpl_added = len(st_labels)
                    edits.setdefault("decisions_log", []).extend([f"post_vlm_{x}" for x in st_logs])
        except Exception as e:
            edits.setdefault("decisions_log", []).append(f"post_vlm_self_tmpl_err:{type(e).__name__}:{e}")

    wall_sec = round(time.time() - t0, 2)
    n_ok = sum(1 for c in calls_telemetry if c["ok"])
    tot_in = sum(c["prompt_tokens"] for c in calls_telemetry)
    tot_out = sum(c["completion_tokens"] for c in calls_telemetry)
    costs = [c["cost_usd"] for c in calls_telemetry]
    tot_cost = None if None in costs else round(sum(costs), 6)
    tot_retries = sum(int(c.get("retries", 0)) for c in calls_telemetry)
    tot_errors = sum(1 for c in calls_telemetry if not c["ok"])
    telemetry = {
        "config": cfg.safe_summary(),
        "wall_sec": wall_sec,
        "num_calls": len(calls_telemetry),
        "total_calls": len(calls_telemetry),
        "num_sheets": len(sheets),
        "num_hunt_regions": len(hunt_regions),
        "clusters_audited": len(selected_clusters),
        "prototypes_propagated": int(edits.get("prototypes_propagated", 0)),
        "hunt_prims_added": int(edits.get("hunt_prims_added", 0)),
        "vlm_self_tmpl_prims_added": int(vlm_self_tmpl_added),
        "ocr_items_audited": len(rev_items) if has_ocr_review else 0,
        "json_success_rate": round(n_ok / max(1, len(calls_telemetry)), 3),
        "input_tokens": tot_in,
        "output_tokens": tot_out,
        "total_prompt_tokens": tot_in,
        "total_completion_tokens": tot_out,
        "total_reasoning_tokens": sum(c["reasoning_tokens"] for c in calls_telemetry),
        "total_cached_tokens": sum(c["cached_tokens"] for c in calls_telemetry),
        "cost_usd": tot_cost,
        "total_cost_usd": tot_cost,
        "retries": tot_retries,
        "errors": tot_errors,
        "call_details": calls_telemetry,
    }

    out_payload = {
        "ok": n_ok > 0,
        "edits": edits,
        "gatekeeper": gate_res,
        "sheets_summary": [
            {"sheet_index": sh["sheet_index"], "cluster_ids": sh["cluster_ids"], "result": res}
            for sh, res in sheet_results
        ],
        "hunt_summary": [
            {
                "hunt_id": hr["hunt_id"],
                "zone_type": hr["zone_type"],
                "bbox": hr["bbox"],
                "target_classes": hr["target_classes"],
                "trigger_texts": hr["trigger_texts"],
                "result": res,
            }
            for hr, res in hunt_results
        ],
        "ocr_audit": ocr_res,
        "telemetry": telemetry,
    }
    (work_dir / "vlm_audit_pass1.json").write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_payload


def should_trigger_pass2(verify_res: dict[str, Any], pass2_mode: str = "auto") -> bool:
    """Decide whether the optional 1-shot Pass 2 VLM check should run."""
    if pass2_mode == "never":
        return False
    if pass2_mode == "always":
        return True
    # auto: trigger ONLY on genuine red flags!
    if not verify_res.get("strict_valid", True):
        return True
    sem_counts = verify_res.get("semantic_counts") or {}
    target_used = verify_res.get("target_classes_used") or []
    if not target_used:
        return True
    # Trigger if any predicted target class has suspiciously tiny primitive count (<= 3 prims) -> high FP risk!
    tiny_risk = [
        c for c in target_used
        if int(sem_counts.get(c, 0)) <= 3
        and c not in ("single_leaf_door", "fire_hydrant", "opening", "pile", "concrete_column", "steel_column")
    ]
    if tiny_risk:
        return True
    if float(verify_res.get("target_primitive_ratio", 1.0)) < 0.20:
        return True
    return False


def run_vlm_pass2_check(
    *,
    work_dir: Path,
    verify_res: dict[str, Any],
    audit_packet: dict[str, Any],
    config: VLMConfig | None = None,
    client: VLMClient | None = None,
) -> dict[str, Any]:
    """Optional 1-shot post-compile VLM sanity check on verify_semantics.png."""
    cfg = client.config if client is not None else config or resolve_vlm_config()
    sem_img = Path(verify_res["semantic_map_image"]) if verify_res.get("semantic_map_image") else (work_dir / "verify_semantics.png")
    orig_img = work_dir / "vlm_orig_overview.png"
    if not sem_img.is_file():
        return {"ok": False, "edits": {}, "telemetry": {"skipped": True}}

    sys_prompt = (
        "You are performing a fast final QA check on a compiled CAD semantic map before submission.\n"
        "Inspect the final color-coded semantic map and class counts ONLY to catch glaring false-positive classes "
        "(e.g. a spurious 2-primitive class that does not exist in the drawing) or a gross class swap.\n"
        "If everything looks clean, return empty lists!\n"
        "Return ONLY a strict JSON object:\n"
        "{\n"
        '  "drop_classes": [{"semantic": "<class>", "confidence": "high"|"medium", "reason": "<short>"}],\n'
        '  "reclassify_classes": [{"from": "<old>", "to": "<new>", "confidence": "high"|"medium", "reason": "<short>"}],\n'
        '  "notes": "<1 sentence>"\n'
        "}"
    )
    user_text = (
        "Final compiled verification summary:\n"
        + json.dumps(
            {
                "drawing_type": audit_packet.get("drawing_type"),
                "drawing_subtype": audit_packet.get("drawing_subtype"),
                "semantic_counts": verify_res.get("semantic_counts"),
                "target_classes_used": verify_res.get("target_classes_used"),
                "warnings": verify_res.get("warnings"),
                "ocr_keywords": (audit_packet.get("ocr_keywords") or [])[:30],
            },
            ensure_ascii=False,
        )
    )
    client = client if client is not None else VLMClient(cfg)
    imgs = [p for p in (orig_img, sem_img) if p.is_file()]
    res, tel = client.call_json(
        task_name="pass2_qa",
        system_prompt=sys_prompt,
        user_text=user_text,
        image_paths=imgs,
    )

    drop_classes: list[str] = []
    reclassify_classes: dict[str, str] = {}
    used = set(verify_res.get("target_classes_used") or [])
    cs_map = {cs["semantic"]: cs for cs in (audit_packet.get("class_summaries") or []) if cs.get("semantic")}
    if isinstance(res, dict):
        for item in res.get("drop_classes") or []:
            if isinstance(item, dict) and str(item.get("confidence", "")).lower() == "high":
                s = str(item.get("semantic") or "").strip()
                cs = cs_map.get(s) or {}
                is_prot, _ = _is_protected_auto_class(s, cs, audit_packet, dtype_flipped=False) if cs else (False, "")
                if s in used and not is_prot:
                    drop_classes.append(s)
        for item in res.get("reclassify_classes") or []:
            if isinstance(item, dict) and str(item.get("confidence", "")).lower() == "high":
                o = str(item.get("from") or "").strip()
                n = str(item.get("to") or "").strip()
                cs = cs_map.get(o) or {}
                is_prot, _ = _is_protected_auto_class(o, cs, audit_packet, dtype_flipped=False) if cs else (False, "")
                is_bad_fix_swap = (o in FIXTURE_AND_FURNITURE_CLASSES) and (n in ENVELOPE_AND_STRUCT_CLASSES)
                if o in used and (n in VALID_SEMANTICS or n == "") and o != n and not is_prot and not is_bad_fix_swap:
                    reclassify_classes[o] = n

    out = {
        "ok": tel["ok"],
        "edits": {"drop_classes": sorted(set(drop_classes)), "reclassify_classes": reclassify_classes},
        "raw": res,
        "telemetry": tel,
    }
    (work_dir / "vlm_audit_pass2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
