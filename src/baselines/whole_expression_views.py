"""Fixed candidate views for the whole-expression box-wise baseline.

The view deliberately contains no parser output or ground-truth metadata.  A
candidate is evaluated independently: it is red in the overview and every
other candidate is drawn in the same neutral gray style.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from PIL import Image, ImageDraw

from src.verification.views import clip_bbox


@dataclass(slots=True)
class WholeExpressionVisualInputs:
    """Ephemeral images and JSON-safe metadata for one WEV candidate."""

    images: list[Image.Image]
    view_type: str
    metadata: dict[str, Any]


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


def _highlighted_image(
    image: Image.Image,
    candidate: dict[str, Any],
    all_candidates: Sequence[dict[str, Any]],
) -> Image.Image:
    """Draw one red active box and neutral gray boxes for all other candidates."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    line_width = max(2, round(min(canvas.size) / 300))
    active_id = str(candidate["candidate_id"])
    # Drawing order and policy are fixed for every candidate.  In particular,
    # no winner/runner labels or detector scores are rendered.
    for item in all_candidates:
        item_id = str(item["candidate_id"])
        box = clip_bbox(item["bbox_xyxy"], canvas.width, canvas.height)
        color = "red" if item_id == active_id else "gray"
        draw.rectangle(box, outline=color, width=line_width)
    return canvas


class WholeExpressionCandidateViewBuilder:
    """Build the fixed ``[candidate ROI, full highlighted image]`` view policy."""

    view_policy_version = "wev-v1-roi+full-red-gray"

    def build(
        self,
        image: Image.Image,
        candidate: dict[str, Any],
        all_target_candidates: Sequence[dict[str, Any]],
    ) -> WholeExpressionVisualInputs:
        if "candidate_id" not in candidate or "bbox_xyxy" not in candidate:
            raise ValueError("candidate must contain candidate_id and bbox_xyxy")
        source = image.convert("RGB")
        active_box = clip_bbox(candidate["bbox_xyxy"], source.width, source.height)
        roi, roi_box = _crop(source, active_box)
        candidates = list(all_target_candidates)
        if not candidates:
            candidates = [candidate]
        # The active candidate must be present in the candidate set; otherwise a
        # red box could not be rendered and the evaluation would be ambiguous.
        if not any(str(item.get("candidate_id")) == str(candidate["candidate_id"]) for item in candidates):
            raise ValueError("active candidate is absent from all_target_candidates")
        highlighted = _highlighted_image(source, candidate, candidates)
        metadata = {
            "original_size": {"width": source.width, "height": source.height},
            "candidate_id": str(candidate["candidate_id"]),
            "candidate_bbox_xyxy": list(active_box),
            "roi_bbox_xyxy": roi_box,
            "candidate_ids": [str(item["candidate_id"]) for item in candidates],
            "active_color": "red",
            "other_color": "gray",
            "view_policy_version": self.view_policy_version,
        }
        return WholeExpressionVisualInputs(
            images=[roi, highlighted],
            view_type="whole_expression_roi+full_highlighted",
            metadata=metadata,
        )
