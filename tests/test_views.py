from PIL import Image

from src.verification.views import CandidateViewBuilder, clip_bbox, expand_bbox, union_bbox


def test_bbox_clipping() -> None:
    assert clip_bbox((-5, 10, 120, 90), 100, 80) == (0.0, 10.0, 100.0, 80.0)


def test_contextual_crop_expansion() -> None:
    expanded = expand_bbox((20, 20, 60, 60), 1.5, 100, 100)
    assert expanded == (10.0, 10.0, 70.0, 70.0)
    image = Image.new("RGB", (100, 100), "white")
    candidate = {"candidate_id": "b1", "bbox_xyxy": [20, 20, 60, 60]}
    constraint = {"id": "c1", "type": "attribute", "value": "red"}
    views = CandidateViewBuilder(1.5).build(image, candidate, constraint)
    assert views.images[1].size == (60, 60)
    assert views.metadata["context_factor"] == 1.5


def test_union_bbox() -> None:
    assert union_bbox((10, 20, 30, 40), (25, 5, 80, 50), 100, 100) == (
        10.0,
        5.0,
        80.0,
        50.0,
    )
