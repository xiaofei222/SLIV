"""Single-image public entry point using the retained SLIV core modules."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--expression", required=True)
    parser.add_argument("--qwen-dir", type=Path, required=True)
    parser.add_argument("--detector-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.expression.strip():
        parser.error("expression must not be empty")
    if not args.image.is_file():
        parser.error("image does not exist")
    if not args.qwen_dir.is_dir() or not args.detector_dir.is_dir():
        parser.error("both model directories must already exist")
    if not os.environ.get("HF_HOME"):
        parser.error("set HF_HOME to a model-cache directory")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from PIL import Image
    from src.constraints.partial_parser import PartialConstraintParser
    from src.mllm.qwen3_vl import Qwen3VLClient
    from src.detector.grounding_dino import GroundingDinoCandidateProposer
    from src.baselines.whole_expression_verifier import WholeExpressionVerifier
    from src.baselines.whole_expression_views import WholeExpressionCandidateViewBuilder
    from scripts.context_robust_v3.c3.crmv import select_crmv

    client = Qwen3VLClient(model_id=str(args.qwen_dir.resolve()))
    parsed = PartialConstraintParser(client).parse_partial(args.expression)
    result = {"expression": args.expression, "sap": parsed.to_dict(),
              "prediction": "MISSING", "bbox_xyxy": None, "candidates": []}
    if parsed.status != "FAIL" and parsed.canonical_parse:
        query = parsed.canonical_parse["target_category"].strip().rstrip(".")
        with Image.open(args.image) as opened:
            image = opened.convert("RGB")
        detector = GroundingDinoCandidateProposer(model_id=str(args.detector_dir.resolve()))
        proposals = detector.predict(image, query + ".", box_threshold=0.2, text_threshold=0.2)
        ranked = sorted(proposals, key=lambda row: float(row["score"]), reverse=True)[:10]
        for index, row in enumerate(ranked, 1):
            row["candidate_id"] = f"b{index}"
            row["detector_rank"] = index
        active = ranked[:5]
        verifier, builder = WholeExpressionVerifier(client), WholeExpressionCandidateViewBuilder()
        scored = []
        for candidate in active:
            single = verifier.verify(builder.build(image, candidate, [candidate]), candidate, args.expression)
            multi = verifier.verify(builder.build(image, candidate, active), candidate, args.expression)
            scored.append({**candidate, "z_SOLO": single.log_odds, "z_C5": multi.log_odds})
        selection = select_crmv(scored)
        prediction = selection["prediction"]
        result.update({"target_query": query, "proposals": ranked, "candidates": scored,
                       "prediction": prediction, "selection": selection,
                       "bbox_xyxy": next((row["bbox_xyxy"] for row in scored
                                          if row["candidate_id"] == prediction), None)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
