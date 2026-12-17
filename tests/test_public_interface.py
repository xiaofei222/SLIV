import pytest
from PIL import Image
from scripts.select_from_scores import validate_candidates
from src.baselines.whole_expression_views import WholeExpressionCandidateViewBuilder
from src.baselines.whole_expression_verifier import WholeExpressionVerifier


def test_reject_duplicate_ids():
    row = {"candidate_id":"b1", "detector_rank":1, "bbox_xyxy":[0,0,20,20], "z_SOLO":0.0, "z_C5":1.0}
    with pytest.raises(ValueError, match="duplicate"):
        validate_candidates([row, dict(row)])


def test_two_views_preserve_roi_and_prompt():
    class Client:
        def __init__(self):
            self.prompts = []
        def score_completion(self, prompt, completion, *, images=None):
            self.prompts.append(prompt)
            return -1.0 if completion == "YES" else -2.0
    image = Image.new("RGB", (100, 60), "white")
    a = {"candidate_id":"b1", "bbox_xyxy":[5,5,25,30]}
    b = {"candidate_id":"b2", "bbox_xyxy":[60,5,85,30]}
    builder = WholeExpressionCandidateViewBuilder()
    single, multi = builder.build(image,a,[a]), builder.build(image,a,[a,b])
    assert single.images[0].tobytes() == multi.images[0].tobytes()
    assert single.images[1].tobytes() != multi.images[1].tobytes()
    client = Client()
    verifier = WholeExpressionVerifier(client)
    verifier.verify(single,a,"person holding a phone")
    verifier.verify(multi,a,"person holding a phone")
    assert len(set(client.prompts)) == 1
    assert "person holding a phone" in client.prompts[0]
