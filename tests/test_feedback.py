"""Regression tests for the first update of a preference profile."""

import pytest

from adi import DecisionRequest, FeedbackInput, WeightProfile, decide, feedback
from adi.core import learning


@pytest.fixture
def request_with_profile(tmp_path, monkeypatch):
    engine = learning.LearningEngine(tmp_path)
    monkeypatch.setattr(learning, "LearningEngine", lambda: engine)
    return DecisionRequest(
        profile_id="new-user",
        criteria=[
            dict(name="x", weight=0.9, bounds=(0, 1)),
            dict(name="y", weight=0.1, bounds=(0, 1)),
        ],
        options=[
            dict(
                name=name,
                values=[
                    dict(criterion_name="x", value=x, confidence=1),
                    dict(criterion_name="y", value=y, confidence=1),
                ],
            )
            for name, x, y in [("A", 0.6, 0), ("B", 0, 1)]
        ],
    )


def test_accept_preserves_priorities_and_accumulates(request_with_profile):
    req = request_with_profile
    before = decide(req)
    assert before.best_option == "A"
    for count in (1, 2):
        update = feedback(FeedbackInput(action="accept"), before, req)
        assert update.feedback_count == count
        after = decide(req)
        assert after.best_option == "A"
        x = 0.9 * 1.02**count
        assert after.effective_weights["x"] == pytest.approx(x / (x + 0.1))
    assert before.effective_weights == {"x": 0.9, "y": 0.1}


@pytest.mark.parametrize("action", ["accept", "reject", "override"])
def test_profile_uses_effective_weights_including_disabled_criteria(request_with_profile, action):
    req = request_with_profile
    req.preferences = WeightProfile(weights={"x": 0.0})
    decision = decide(req)
    feedback(
        FeedbackInput(action=action, chosen_option="A" if action == "override" else None),
        decision,
        req,
    )
    req.preferences = None
    assert decide(req).effective_weights == {"x": 0, "y": 1}
