"""Apply the original CRMV rule to a JSON list of paired candidate scores."""
import argparse
import json
import math
from pathlib import Path
from scripts.context_robust_v3.c3.crmv import select_crmv


def validate_candidates(rows):
    if not isinstance(rows, list):
        raise ValueError("input must be a JSON list")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("candidate_id"), str):
            raise ValueError("candidate_id must be a string")
        if row["candidate_id"] in seen:
            raise ValueError("duplicate candidate ID")
        seen.add(row["candidate_id"])
        if not isinstance(row.get("detector_rank"), int) or row["detector_rank"] < 1:
            raise ValueError("detector_rank must be a positive integer")
        box = row.get("bbox_xyxy")
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("bbox_xyxy must contain four numbers")
        values = [float(x) for x in box]
        if not all(math.isfinite(x) for x in values):
            raise ValueError("box coordinates must be finite")
        if values[2] <= values[0] or values[3] <= values[1]:
            raise ValueError("box must have positive area")
        if not all(math.isfinite(float(row[name])) for name in ("z_SOLO", "z_C5")):
            raise ValueError("view scores must be finite")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    args = parser.parse_args()
    rows = validate_candidates(json.loads(args.input.read_text(encoding="utf-8")))
    print(json.dumps(select_crmv(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
