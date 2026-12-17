"""Minimal Transformers client for Qwen3-VL inference and completion scoring."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from src.utils.environment import require_hf_home


ImageInput = str | Path | Image.Image


def sequence_log_likelihood_from_logits(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    completion_start: int,
) -> float:
    """Sum causal token log-probabilities for a possibly multi-token completion."""
    if logits.ndim != 3 or input_ids.ndim != 2:
        raise ValueError("expected logits [batch, sequence, vocab] and input_ids [batch, sequence]")
    if logits.shape[0] != 1 or input_ids.shape[0] != 1:
        raise ValueError("M1 completion scoring currently requires batch size 1")
    sequence_length = input_ids.shape[1]
    if logits.shape[1] != sequence_length:
        raise ValueError("logits and input_ids sequence lengths do not match")
    if not 0 < completion_start < sequence_length:
        raise ValueError("completion_start must identify at least one completion token")

    prediction_logits = logits[:, completion_start - 1 : sequence_length - 1, :].float()
    target_ids = input_ids[:, completion_start:sequence_length]
    token_log_probs = torch.log_softmax(prediction_logits, dim=-1).gather(
        dim=-1, index=target_ids.unsqueeze(-1)
    ).squeeze(-1)
    value = float(token_log_probs.sum().detach().cpu().item())
    if not math.isfinite(value):
        raise RuntimeError("completion sequence log-likelihood is not finite")
    return value


class Qwen3VLClient:
    """Inference-only Qwen3-VL wrapper shared by M0 and M1."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-VL-4B-Instruct",
        dtype: str | torch.dtype = torch.bfloat16,
        device_map: str = "auto",
        max_new_tokens: int = 128,
    ) -> None:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        cache_dir = require_hf_home() / "hub"

        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            cache_dir=cache_dir,
            dtype=dtype,
            device_map=device_map,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        self.last_metrics: dict[str, Any] = {}
        self.last_score_metrics: dict[str, Any] = {}

    @staticmethod
    def _load_image(image: ImageInput) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        with Image.open(image) as opened:
            return opened.convert("RGB")

    def _normalize_images(
        self, images: ImageInput | Sequence[ImageInput] | None
    ) -> list[Image.Image]:
        if images is None:
            return []
        if isinstance(images, (str, Path, Image.Image)):
            return [self._load_image(images)]
        return [self._load_image(image) for image in images]

    def _chat_prefix(self, prompt: str, image_count: int) -> str:
        content: list[dict[str, Any]] = [
            {"type": "image"} for _ in range(image_count)
        ]
        content.append({"type": "text", "text": prompt.strip()})
        messages = [{"role": "user", "content": content}]
        return self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _prepare_inputs(
        self, text: str, images: Sequence[Image.Image]
    ) -> Any:
        processor_kwargs: dict[str, Any] = {
            "text": [text],
            "padding": True,
            "return_tensors": "pt",
        }
        if images:
            processor_kwargs["images"] = list(images)
        return self.processor(**processor_kwargs)

    @staticmethod
    def _peak_gpu_memory_bytes() -> int:
        if not torch.cuda.is_available():
            return 0
        return max(
            torch.cuda.max_memory_allocated(index)
            for index in range(torch.cuda.device_count())
        )

    def generate(
        self,
        image: ImageInput | None,
        prompt: str,
        max_new_tokens: int | None = None,
    ) -> str:
        """Generate a response for an optional image and text prompt."""
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        token_limit = max_new_tokens or self.max_new_tokens
        if token_limit < 1:
            raise ValueError("max_new_tokens must be positive")

        images = self._normalize_images(image)
        chat_text = self._chat_prefix(prompt, len(images))
        inputs = self._prepare_inputs(chat_text, images)
        input_device = next(self.model.parameters()).device
        inputs = inputs.to(input_device)

        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(index)
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=token_limit,
                do_sample=False,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        inference_seconds = time.perf_counter() - started

        trimmed_ids = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        output = self.processor.batch_decode(
            trimmed_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        peak_bytes = self._peak_gpu_memory_bytes()
        self.last_metrics = {
            "inference_seconds": round(inference_seconds, 4),
            "peak_gpu_memory_bytes": int(peak_bytes),
            "peak_gpu_memory_gib": round(peak_bytes / 1024**3, 3),
            "max_new_tokens": token_limit,
        }
        return output

    def score_completion(
        self,
        prompt: str,
        completion: str,
        *,
        images: ImageInput | Sequence[ImageInput] | None = None,
    ) -> float:
        """Score every completion token with teacher-forced causal likelihood.

        The score excludes any end-of-message token. It is valid for both single-
        and multi-token completions and uses the exact Qwen chat generation prefix.
        """
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if not completion:
            raise ValueError("completion must not be empty")

        pil_images = self._normalize_images(images)
        prefix_text = self._chat_prefix(prompt, len(pil_images))
        prefix_inputs = self._prepare_inputs(prefix_text, pil_images)
        full_inputs = self._prepare_inputs(prefix_text + completion, pil_images)
        prefix_ids = prefix_inputs.input_ids
        full_ids = full_inputs.input_ids
        prefix_length = int(prefix_ids.shape[1])
        if full_ids.shape[1] <= prefix_length:
            raise RuntimeError("completion did not add any tokenizer tokens")
        if not torch.equal(prefix_ids, full_ids[:, :prefix_length]):
            raise RuntimeError(
                "chat prefix tokenization changed when completion was appended; "
                "cannot safely align teacher-forced tokens"
            )

        input_device = next(self.model.parameters()).device
        full_inputs = full_inputs.to(input_device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model(**full_inputs, use_cache=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        log_likelihood = sequence_log_likelihood_from_logits(
            outputs.logits,
            full_inputs.input_ids,
            prefix_length,
        )
        completion_token_count = int(full_ids.shape[1] - prefix_length)
        peak_bytes = self._peak_gpu_memory_bytes()
        self.last_score_metrics = {
            "completion": completion,
            "completion_token_count": completion_token_count,
            "sequence_log_likelihood": log_likelihood,
            "inference_seconds": float(elapsed),
            "peak_gpu_memory_bytes": int(peak_bytes),
            "peak_gpu_memory_gib": round(peak_bytes / 1024**3, 3),
        }
        return log_likelihood
