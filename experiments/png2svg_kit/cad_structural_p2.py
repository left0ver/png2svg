"""General Structural Steel/Core Extensions: Shear-Core Walls (P2).

100% general, zero-training structural extension:
- `propose_core_walls`: Finds pairs of `shaft_end` / short `wall` end-caps aligned
  along parallel wall corridors (`55 <= length <= 260px`) where BOTH parallel rails
  are supported by existing ink & detected lines. Cleanly relabels matching boundary
  lines or splits continuous beam/wall lines at the shaft-end cap boundaries
  (preserving external `concrete_beam` segments while unlocking core `wall`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from cad_blocks import Proposal, line, supported, valid_patch


def propose_core_walls(
    gray: np.ndarray,
    ink: np.ndarray,
    prims: list[dict[str, Any]],
    extra_caps: list[dict[str, Any]] | None = None,
) -> list[Proposal]:
    """Reconstruct parallel core/shear wall rails connecting aligned short `wall` end-caps."""
    caps: list[dict[str, Any]] = []
    seen_mids: list[tuple[float, float]] = []
    for src in (prims, extra_caps or []):
        for p in src:
            if p.get("deleted") or p.get("type") != "line":
                continue
            if (p.get("semantic") or "").strip() != "wall":
                continue
            L = float(p.get("length", 0.0))
            if not (6.0 <= L <= 24.0):
                continue
            mx = 0.5 * (float(p["x1"]) + float(p["x2"]))
            my = 0.5 * (float(p["y1"]) + float(p["y2"]))
            if any(math.hypot(mx - sx, my - sy) < 3.0 for sx, sy in seen_mids):
                continue
            seen_mids.append((mx, my))
            # Assign synthetic negative id if coming from pre-apply extra_caps
            if "id" not in p:
                p = {**p, "id": -(len(caps) + 1)}
            caps.append(p)
    if len(caps) < 2:
        return []

    cand_pairs: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for i in range(len(caps)):
        a = caps[i]
        la = float(a["length"])
        ux, uy = (float(a["x2"]) - float(a["x1"])) / la, (float(a["y2"]) - float(a["y1"])) / la
        nx, ny = -uy, ux
        amx, amy = 0.5 * (float(a["x1"]) + float(a["x2"])), 0.5 * (float(a["y1"]) + float(a["y2"]))
        for j in range(i + 1, len(caps)):
            b = caps[j]
            lb = float(b["length"])
            if abs(la - lb) > 3.5:
                continue
            vx, vy = (float(b["x2"]) - float(b["x1"])) / lb, (float(b["y2"]) - float(b["y1"])) / lb
            if abs(ux * vx + uy * vy) < 0.96:
                continue
            bmx, bmy = 0.5 * (float(b["x1"]) + float(b["x2"])), 0.5 * (float(b["y1"]) + float(b["y2"]))
            d_lat = abs((bmx - amx) * ux + (bmy - amy) * uy)
            d_lon = abs((bmx - amx) * nx + (bmy - amy) * ny)
            if d_lat <= 3.0 and 55.0 <= d_lon <= 260.0:
                cand_pairs.append((d_lon, a, b))

    cand_pairs.sort(key=lambda z: z[0])
    chosen_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for _, a, b in cand_pairs:
        amx, amy = 0.5 * (float(a["x1"]) + float(a["x2"])), 0.5 * (float(a["y1"]) + float(a["y2"]))
        bmx, bmy = 0.5 * (float(b["x1"]) + float(b["x2"])), 0.5 * (float(b["y1"]) + float(b["y2"]))
        lon_vec_x, lon_vec_y = bmx - amx, bmy - amy
        lon_norm = max(1e-6, math.hypot(lon_vec_x, lon_vec_y))
        lx, ly = lon_vec_x / lon_norm, lon_vec_y / lon_norm
        has_mid = False
        for c in caps:
            if c["id"] in (a["id"], b["id"]):
                continue
            cmx, cmy = 0.5 * (float(c["x1"]) + float(c["x2"])), 0.5 * (float(c["y1"]) + float(c["y2"]))
            t_c = (cmx - amx) * lx + (cmy - amy) * ly
            d_c = abs((cmx - amx) * (-ly) + (cmy - amy) * lx)
            if 5.0 < t_c < lon_norm - 5.0 and d_c <= 4.0:
                has_mid = True
                break
        if not has_mid:
            chosen_pairs.append((a, b))

    all_lines = [p for p in prims if not p.get("deleted") and p["type"] == "line"]
    consumed_ids: set[int] = set()
    props: list[Proposal] = []

    for a, b in chosen_pairs:
        pA1, pA2 = (float(a["x1"]), float(a["y1"])), (float(a["x2"]), float(a["y2"]))
        pB1, pB2 = (float(b["x1"]), float(b["y1"])), (float(b["x2"]), float(b["y2"]))
        if math.hypot(pA1[0] - pB1[0], pA1[1] - pB1[1]) + math.hypot(pA2[0] - pB2[0], pA2[1] - pB2[1]) > (
            math.hypot(pA1[0] - pB2[0], pA1[1] - pB2[1]) + math.hypot(pA2[0] - pB1[0], pA2[1] - pB1[1])
        ):
            pB1, pB2 = pB2, pB1

        rails = [(pA1, pB1), (pA2, pB2)]
        rail_objs = [line(q1, q2, "wall") for q1, q2 in rails]
        if not all(r["length"] >= 55.0 and supported(ink, [r], 0.80) for r in rail_objs):
            continue

        add_list: list[dict[str, Any]] = []
        rem_ids: list[int] = []
        labels: dict[int, str] = {}
        matched_rails = 0

        for (q1, q2), r_obj in zip(rails, rail_objs):
            rl = float(r_obj["length"])
            rx, ry = (q2[0] - q1[0]) / rl, (q2[1] - q1[1]) / rl
            best_cov = 0.0
            rail_matched = False
            for p in all_lines:
                if p["id"] in consumed_ids:
                    continue
                ps = (p.get("semantic") or "").strip()
                pl = float(p.get("length", 0.0))
                if pl < 15.0 or ps == "grid":
                    continue
                vx, vy = (float(p["x2"]) - float(p["x1"])) / pl, (float(p["y2"]) - float(p["y1"])) / pl
                if abs(rx * vx + ry * vy) < 0.96:
                    continue
                dp = abs((float(p["x1"]) - q1[0]) * (-ry) + (float(p["y1"]) - q1[1]) * rx)
                if dp > 2.8:
                    continue
                t1 = (float(p["x1"]) - q1[0]) * rx + (float(p["y1"]) - q1[1]) * ry
                t2 = (float(p["x2"]) - q1[0]) * rx + (float(p["y2"]) - q1[1]) * ry
                tmin, tmax = min(t1, t2), max(t1, t2)
                ov = min(rl, tmax) - max(0.0, tmin)
                if ov <= 0.45 * min(rl, pl):
                    continue
                best_cov = max(best_cov, ov / rl)
                if ps not in ("", "concrete_beam", "opening", "wall"):
                    continue
                rail_matched = True
                if tmin >= -8.0 and tmax <= rl + 8.0 and ps != "wall":
                    labels[p["id"]] = "wall"
                    consumed_ids.add(p["id"])
                elif tmin < -12.0 or tmax > rl + 12.0:
                    rem_ids.append(p["id"])
                    consumed_ids.add(p["id"])
                    off_q = ((float(p["x1"]) - q1[0]) * (-ry) + (float(p["y1"]) - q1[1]) * rx) if dp <= 1.8 else 0.0
                    w1 = (q1[0] - off_q * ry, q1[1] + off_q * rx)
                    w2 = (q2[0] - off_q * ry, q2[1] + off_q * rx)
                    add_list.append(line(w1, w2, "wall"))
                    if tmin < -12.0:
                        e_start = (q1[0] + tmin * rx - off_q * ry, q1[1] + tmin * ry + off_q * rx)
                        add_list.append(line(e_start, w1, ps))
                    if tmax > rl + 12.0:
                        e_end = (q1[0] + tmax * rx - off_q * ry, q1[1] + tmax * ry + off_q * rx)
                        add_list.append(line(w2, e_end, ps))
                    best_cov = 1.0
                    break
            if rail_matched:
                matched_rails += 1
            if best_cov < 0.50:
                add_list.append(r_obj)

        # Require at least 1 matching existing rail line along corridor (prevents isolated open false walls)
        if matched_rails < 1 or (not add_list and not labels):
            continue
        pts_x = [pA1[0], pA2[0], pB1[0], pB2[0]]
        pts_y = [pA1[1], pA2[1], pB1[1], pB2[1]]
        box = (min(pts_x) - 3.0, min(pts_y) - 3.0, max(pts_x) + 3.0, max(pts_y) + 3.0)
        prop = Proposal("core_wall_rails", box, add=add_list, remove=rem_ids, labels=labels)
        if valid_patch(ink, prims, prop):
            props.append(prop)
    return props


def propose_structural_p2(
    gray: np.ndarray,
    ink: np.ndarray,
    prims: list[dict[str, Any]],
    extra_caps: list[dict[str, Any]] | None = None,
) -> list[Proposal]:
    """Run P2 structural extensions returning verified Proposals."""
    return propose_core_walls(gray, ink, prims, extra_caps=extra_caps)
