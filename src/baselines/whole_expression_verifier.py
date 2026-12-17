"""Whole-expression (box-wise) YES/NO verification baseline."""

from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from src.baselines.whole_expression_views import WholeExpressionVisualInputs


WHOLE_EXPRESSION_PROMPT_TEMPLATE = (
    "The RED highlighted candidate is the object being evaluated.\n"
    "Considering the complete referring expression below, determine whether "
    "the RED candidate satisfies the expression as a whole.\n\n"
    "Referring expression:\n"
    '"{expression}"\n\n'
    "Answer only YES or NO."
)


def build_whole_expression_prompt(expression: str) -> str:
    """Render the preregistered prompt without parser constraints or GT."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression must be a non-empty string")
    return WHOLE_EXPRESSION_PROMPT_TEMPLATE.format(expression=expression.strip())


def normalized_binary_score(logp_yes: float, logp_no: float) -> tuple[float, float]:
    """Stable two-way softmax used by the frozen CVM verifier."""
    if not math.isfinite(float(logp_yes)) or not math.isfinite(float(logp_no)):
        raise ValueError("YES/NO log-likelihoods must be finite")
    maximum = max(float(logp_yes), float(logp_no))
    yes_mass = math.exp(float(logp_yes) - maximum)
    no_mass = math.exp(float(logp_no) - maximum)
    denominator = yes_mass + no_mass
    return yes_mass / denominator, no_mass / denominator


@dataclass(slots=True)
class WholeExpressionVerification:
    candidate_id: str
    expression: str
    prompt: str
    logp_yes: float
    logp_no: float
    verification_score: float
    p_no: float
    log_odds: float
    decision: str
    view_type: str
    view_metadata: dict[str, Any]
    yes_token_count: int = 0
    no_token_count: int = 0
    timing_seconds: float = 0.0
    model_calls: int = 2

    def __post_init__(self) -> None:
        values = (self.logp_yes, self.logp_no, self.verification_score, self.p_no, self.log_odds)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("WEV scores must be finite")
        if not 0.0 <= self.verification_score <= 1.0 or not 0.0 <= self.p_no <= 1.0:
            raise ValueError("verification scores must be within [0, 1]")
        if not math.isclose(self.verification_score + self.p_no, 1.0, abs_tol=1e-6):
            raise ValueError("YES and NO scores must sum to one")
        if self.decision not in {"YES", "NO"}:
            raise ValueError("decision must be YES or NO")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        # Keep the research-facing name explicit and avoid calling this a
        # calibrated probability.
        result["verification_score"] = float(self.verification_score)
        return result


class WholeExpressionVerifier:
    """Score a candidate against the complete referring expression."""

    prompt_version = "wev-v1-fixed-whole-expression"

    def __init__(self, client: Any) -> None:
        self.client = client

    def verify(
        self,
        visual_inputs: WholeExpressionVisualInputs,
        candidate: dict[str, Any],
        expression: str,
    ) -> WholeExpressionVerification:
        prompt = build_whole_expression_prompt(expression)
        started = time.perf_counter()
        logp_yes = float(self.client.score_completion(prompt, "YES", images=visual_inputs.images))
        yes_metrics = getattr(self.client, "last_score_metrics", {}) or {}
        yes_tokens = int(yes_metrics.get("completion_token_count", 0))
        logp_no = float(self.client.score_completion(prompt, "NO", images=visual_inputs.images))
        no_metrics = getattr(self.client, "last_score_metrics", {}) or {}
        no_tokens = int(no_metrics.get("completion_token_count", 0))
        score, p_no = normalized_binary_score(logp_yes, logp_no)
        return WholeExpressionVerification(
            candidate_id=str(candidate["candidate_id"]),
            expression=expression,
            prompt=prompt,
            logp_yes=logp_yes,
            logp_no=logp_no,
            verification_score=float(score),
            p_no=float(p_no),
            log_odds=float(logp_yes - logp_no),
            decision="YES" if score >= 0.5 else "NO",
            view_type=visual_inputs.view_type,
            view_metadata=dict(visual_inputs.metadata),
            yes_token_count=yes_tokens,
            no_token_count=no_tokens,
            timing_seconds=float(time.perf_counter() - started),
        )


def select_best_candidate(
    evaluations: Sequence[WholeExpressionVerification],
) -> WholeExpressionVerification | None:
    """Argmax verification score with ascending candidate-id tie-break."""
    if not evaluations:
        return None

    def candidate_id_key(item: WholeExpressionVerification) -> tuple[str, int | str]:
        value = str(item.candidate_id)
        match = re.match(r"^(.*?)(\d+)$", value)
        if match:
            return match.group(1), int(match.group(2))
        return value, value

    return sorted(
        evaluations,
        key=lambda item: (-float(item.verification_score), candidate_id_key(item)),
    )[0]







