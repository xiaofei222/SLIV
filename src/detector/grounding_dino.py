"""Hugging Face Grounding DINO candidate proposal wrapper."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor, GroundingDinoForObjectDetection

from src.utils.environment import require_hf_home


ImageInput = str | Path | Image.Image


class GroundingDinoCandidateProposer:
    """Generate high-recall candidate boxes without referring-expression reasoning."""

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type != "cuda":
            raise RuntimeError("CUDA is required for the Grounding DINO GPU smoke test.")

        cache_dir = require_hf_home() / "hub"
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        self.model = GroundingDinoForObjectDetection.from_pretrained(
            model_id, cache_dir=cache_dir
        ).to(self.device)
        self.model.eval()
        self.last_metrics: dict[str, Any] = {}

    @staticmethod
    def _load_image(image: ImageInput) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        with Image.open(image) as opened:
            return opened.convert("RGB")

    def predict(
        self,
        image: ImageInput,
        text_prompt: str,
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
    ) -> list[dict[str, Any]]:
        """Return candidate boxes in original-image pixel-space ``xyxy`` format."""
        if not text_prompt.strip():
            raise ValueError("text_prompt must not be empty")
        for name, value in (
            ("box_threshold", box_threshold),
            ("text_threshold", text_threshold),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")

        pil_image = self._load_image(image)
        width, height = pil_image.size
        inputs = self.processor(
            images=pil_image, text=text_prompt.strip(), return_tensors="pt"
        ).to(self.device)

        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model(**inputs)
        torch.cuda.synchronize(self.device)
        inference_seconds = time.perf_counter() - started

        processed = self.processor.post_process_grounded_object_detection(
            outputs,
            input_ids=inputs["input_ids"],
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(height, width)],
        )[0]

        candidates: list[dict[str, Any]] = []
        clamped_box_count = 0
        for index, (box_tensor, score_tensor, label) in enumerate(
            zip(processed["boxes"], processed["scores"], processed["text_labels"]),
            start=1,
        ):
            raw_box = [float(value) for value in box_tensor.detach().cpu().tolist()]
            if not all(math.isfinite(value) for value in raw_box):
                raise RuntimeError(f"Model returned a non-finite bbox: {raw_box}")
            x1, y1, x2, y2 = raw_box
            bounded = [
                min(max(x1, 0.0), float(width)),
                min(max(y1, 0.0), float(height)),
                min(max(x2, 0.0), float(width)),
                min(max(y2, 0.0), float(height)),
            ]
            if any(abs(before - after) > 1e-4 for before, after in zip(raw_box, bounded)):
                clamped_box_count += 1
            x1, y1, x2, y2 = bounded
            if x2 < x1 or y2 < y1:
                raise RuntimeError(f"Model returned an invalid bbox: {raw_box}")
            if not (0.0 <= x1 <= x2 <= width and 0.0 <= y1 <= y2 <= height):
                raise RuntimeError(f"BBox bounds check failed: {bounded}")

            clean_label = str(label).strip().strip(" .")
            candidates.append(
                {
                    "candidate_id": f"b{index}",
                    "bbox_xyxy": [round(value, 3) for value in bounded],
                    "score": round(float(score_tensor.detach().cpu().item()), 6),
                    "label": clean_label,
                }
            )

        self.last_metrics = {
            "inference_seconds": round(inference_seconds, 4),
            "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(self.device)),
            "peak_gpu_memory_gib": round(
                torch.cuda.max_memory_allocated(self.device) / 1024**3, 3
            ),
            "original_width": width,
            "original_height": height,
            "bbox_bounds_checked": True,
            "clamped_box_count": clamped_box_count,
        }
        return candidates
