import pytest

from backend.services.filler_detection_service import FillerDetectionService


@pytest.mark.parametrize(
    ("text", "filler"),
    [
        ("I like Python. It was like, difficult at first.", "like"),
        ("So, I paused. I wrote notes so that I could remember.", "so"),
        ("Well, I paused. The demo worked well.", "well"),
    ],
)
def test_genuine_usage_does_not_hide_nearby_filler(text, filler):
    assert FillerDetectionService().detect(text).count(filler) == 1


@pytest.mark.parametrize(
    ("text", "word"),
    [("I like Python.", "like"), ("So that we can test it.", "so"), ("Well-known tools help.", "well")],
)
def test_genuine_word_is_not_a_filler(text, word):
    assert word not in FillerDetectionService().detect(text)
