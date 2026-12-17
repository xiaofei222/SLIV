"""Candidate-specific visual view construction for M1 verification."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from PIL import Image, ImageDraw


BBox = tuple[float, float, float, float]


def clip_bbox(bbox: Sequence[float], width: int, height: int) -> BBox:
    """Clip an ``xyxy`` box to image bounds and reject zero-area boxes."""
    if len(bbox) != 4:
        raise ValueError("bbox must contain exactly four coordinates")
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    values = [float(value) for value in bbox]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("bbox coordinates must be finite")
    x1, y1, x2, y2 = values
    clipped = (
        min(max(x1, 0.0), float(width)),
        min(max(y1, 0.0), float(height)),
        min(max(x2, 0.0), float(width)),
        min(max(y2, 0.0), float(height)),
    )
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        raise ValueError(f"bbox has no valid area after clipping: {clipped}")
    return clipped


def expand_bbox(
    bbox: Sequence[float], factor: float, width: int, height: int
) -> BBox:
    """Expand a box around its center and clip it to image bounds."""
    if factor < 1.0:
        raise ValueError("expansion factor must be at least 1.0")
    x1, y1, x2, y2 = clip_bbox(bbox, width, height)
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    half_width = (x2 - x1) * factor / 2.0
    half_height = (y2 - y1) * factor / 2.0
    return clip_bbox(
        (center_x - half_width, center_y - half_height,
         center_x + half_width, center_y + half_height),
        width,
        height,
    )


def union_bbox(
    first: Sequence[float], second: Sequence[float], width: int, height: int
) -> BBox:
    """Return the clipped union of two valid ``xyxy`` boxes."""
    a = clip_bbox(first, width, height)
    b = clip_bbox(second, width, height)
    return clip_bbox(
        (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])),
        width,
        height,
    )


def _crop(image: Image.Image, bbox: Sequence[float]) -> tuple[Image.Image, list[int]]:
    clipped = clip_bbox(bbox, image.width, image.height)
    pixel_box = [
        max(0, math.floor(clipped[0])),
        max(0, math.floor(clipped[1])),
        min(image.width, math.ceil(clipped[2])),
        min(image.height, math.ceil(clipped[3])),
    ]
    if pixel_box[2] <= pixel_box[0] or pixel_box[3] <= pixel_box[1]:
        raise ValueError(f"crop has no pixel area: {pixel_box}")
    return image.crop(tuple(pixel_box)), pixel_box


def draw_candidate_overview(
    image: Image.Image,
    target_candidates: Sequence[dict[str, Any]],
    reference_candidates: Sequence[dict[str, Any]] = (),
    active_candidate_id: str | None = None,
    active_reference_id: str | None = None,
) -> Image.Image:
    """Draw target boxes in red/orange and reference boxes in blue."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    line_width = max(2, round(min(canvas.size) / 300))
    for candidate in target_candidates:
        bbox = clip_bbox(candidate["bbox_xyxy"], canvas.width, canvas.height)
        active = candidate.get("candidate_id") == active_candidate_id
        color = "red" if active or active_candidate_id is None else "orange"
        draw.rectangle(bbox, outline=color, width=line_width)
        draw.text((bbox[0] + 2, bbox[1] + 2), str(candidate["candidate_id"]), fill=color)
    for candidate in reference_candidates:
        bbox = clip_bbox(candidate["bbox_xyxy"], canvas.width, canvas.height)
        active = candidate.get("candidate_id") == active_reference_id
        color = "blue" if active or active_reference_id is None else "deepskyblue"
        draw.rectangle(bbox, outline=color, width=line_width)
        draw.text((bbox[0] + 2, bbox[1] + 2), str(candidate["candidate_id"]), fill=color)
    return canvas


@dataclass(slots=True)
class CandidateVisualInputs:
    """Ephemeral images plus JSON-safe metadata for a verification cell."""

    images: list[Image.Image]
    view_type: str
    metadata: dict[str, Any]


class CandidateViewBuilder:
    """Build constraint-aware views without persisting candidate crops."""

    def __init__(self, context_factor: float = 1.4) -> None:
        if not 1.3 <= context_factor <= 1.5:
            raise ValueError("context_factor must be between 1.3 and 1.5")
        self.context_factor = context_factor

    def build(
        self,
        image: Image.Image,
        candidate: dict[str, Any],
        constraint: dict[str, Any],
        *,
        reference_candidate: dict[str, Any] | None = None,
        target_candidates: Sequence[dict[str, Any]] = (),
    ) -> CandidateVisualInputs:
        """Construct the appropriate ephemeral visual inputs for one constraint."""
        source = image.convert("RGB")
        target_box = clip_bbox(
            candidate["bbox_xyxy"], source.width, source.height
        )
        constraint_type = str(constraint["type"])
        metadata: dict[str, Any] = {
            "original_size": {"width": source.width, "height": source.height},
            "target_bbox_xyxy": list(target_box),
        }

        if constraint_type == "category":
            roi, roi_box = _crop(source, target_box)
            overview = draw_candidate_overview(
                source, [candidate], active_candidate_id=candidate["candidate_id"]
            )
            metadata["roi_bbox_xyxy"] = roi_box
            return CandidateVisualInputs(
                [roi, overview], "category_roi+highlight", metadata
            )

        if constraint_type == "attribute":
            roi, roi_box = _crop(source, target_box)
            context_box = expand_bbox(
                target_box, self.context_factor, source.width, source.height
            )
            context, context_pixel_box = _crop(source, context_box)
            metadata.update(
                {
                    "roi_bbox_xyxy": roi_box,
                    "context_bbox_xyxy": context_pixel_box,
                    "context_factor": self.context_factor,
                }
            )
            return CandidateVisualInputs(
                [roi, context], "attribute_roi+context", metadata
            )

        if constraint_type == "relation":
            if reference_candidate is None:
                raise ValueError("relation view requires a reference candidate")
            reference_box = clip_bbox(
                reference_candidate["bbox_xyxy"], source.width, source.height
            )
            combined_box = union_bbox(
                target_box, reference_box, source.width, source.height
            )
            combined, combined_pixel_box = _crop(source, combined_box)
            overview = draw_candidate_overview(
                source,
                [candidate],
                [reference_candidate],
                active_candidate_id=candidate["candidate_id"],
                active_reference_id=reference_candidate["candidate_id"],
            )
            metadata.update(
                {
                    "reference_candidate_id": reference_candidate["candidate_id"],
                    "reference_bbox_xyxy": list(reference_box),
                    "union_bbox_xyxy": combined_pixel_box,
                }
            )
            return CandidateVisualInputs(
                [combined, overview], "relation_union+dual_highlight", metadata
            )

        all_targets = list(target_candidates) or [candidate]
        overview = draw_candidate_overview(
            source,
            all_targets,
            active_candidate_id=candidate["candidate_id"],
        )
        if constraint_type == "count":
            metadata["target_candidate_bboxes"] = [
                list(clip_bbox(item["bbox_xyxy"], source.width, source.height))
                for item in all_targets
            ]
            return CandidateVisualInputs([overview], "count_global", metadata)

        if constraint_type == "ordinal":
            context_box = expand_bbox(target_box, 1.5, source.width, source.height)
            context, context_pixel_box = _crop(source, context_box)
            metadata.update(
                {
                    "context_bbox_xyxy": context_pixel_box,
                    "target_candidate_bboxes": [
                        list(clip_bbox(item["bbox_xyxy"], source.width, source.height))
                        for item in all_targets
                    ],
                }
            )
            return CandidateVisualInputs(
                [overview, context], "ordinal_global+context", metadata
            )

        raise ValueError(f"Unsupported constraint type: {constraint_type}")
