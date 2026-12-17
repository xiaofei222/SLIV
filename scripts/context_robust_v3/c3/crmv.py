#!/usr/bin/env python3
"""Frozen Context-Robust Margin Verification (CRMV) rule."""
from __future__ import annotations

import hashlib
import json
from typing import Any


def _box_hash(candidate: dict[str, Any]) -> str:
    box = [float(x) for x in candidate["bbox_xyxy"]]
    payload = {
        "rank": int(candidate["detector_rank"]),
        "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _base_key(candidate: dict[str, Any]) -> tuple[Any, ...]:
    return (int(candidate["detector_rank"]), _box_hash(candidate), str(candidate["candidate_id"]))


def _argmax_score(candidates: list[dict[str, Any]], field: str) -> str | None:
    if not candidates:
        return None
    return min(candidates, key=lambda c: (-float(c[field]),) + _base_key(c))["candidate_id"]


def select_crmv(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the frozen CRMV selection and diagnostic margins.

    Candidate rows must contain candidate_id, detector_rank, bbox_xyxy,
    z_SOLO, and z_C5.  K=0 is MISSING; K=1 selects the only candidate.
    """
    if not candidates:
        return {"prediction": "MISSING", "margins": []}
    if len(candidates) == 1:
        only = candidates[0]
        return {
            "prediction": only["candidate_id"],
            "solo_argmax": only["candidate_id"],
            "c5_argmax": only["candidate_id"],
            "margins": [{"candidate_id": only["candidate_id"], "m_SOLO": None, "m_C5": None, "R": None}],
        }
    enriched: list[dict[str, Any]] = []
    for candidate in candidates:
        others = [x for x in candidates if x["candidate_id"] != candidate["candidate_id"]]
        m_solo = float(candidate["z_SOLO"]) - max(float(x["z_SOLO"]) for x in others)
        m_c5 = float(candidate["z_C5"]) - max(float(x["z_C5"]) for x in others)
        enriched.append({
            "candidate": candidate,
            "m_SOLO": m_solo,
            "m_C5": m_c5,
            "R": min(m_solo, m_c5),
        })
    winner = min(
        enriched,
        key=lambda x: (
            -x["R"],
            -(x["m_SOLO"] + x["m_C5"]) / 2.0,
            -x["m_C5"],
            -float(x["candidate"]["z_C5"]),
        ) + _base_key(x["candidate"]),
    )
    return {
        "prediction": winner["candidate"]["candidate_id"],
        "solo_argmax": _argmax_score(candidates, "z_SOLO"),
        "c5_argmax": _argmax_score(candidates, "z_C5"),
        "margins": [
            {"candidate_id": x["candidate"]["candidate_id"], "m_SOLO": x["m_SOLO"], "m_C5": x["m_C5"], "R": x["R"]}
            for x in enriched
        ],
    }


def shift_context(candidates: list[dict[str, Any]], *, solo_shift: float = 0.0, c5_shift: float = 0.0) -> list[dict[str, Any]]:
    shifted = []
    for candidate in candidates:
        row = dict(candidate)
        row["z_SOLO"] = float(row["z_SOLO"]) + solo_shift
        row["z_C5"] = float(row["z_C5"]) + c5_shift
        shifted.append(row)
    return shifted
