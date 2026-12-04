import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "independent"))
import neon_mgsm as nm  # noqa: E402


def test_scoring_and_clean_parse_rules():
    assert nm.score_response("work...\nAnswer: 18", 18) == (1, True)
    assert nm.score_response("work\nAnswer: 1,250.", 1250) == (1, True)
    assert nm.score_response("Answer: 19", 18) == (0, True)
    assert nm.score_response("The answer is 18", 18) == (0, False)          # no final Answer line: unclean and wrong
    assert nm.score_response("Answer: 18\nI hope that helps", 18) == (0, False)  # Answer line must be the last line
    assert nm.score_response("", 18) == (0, False)


def test_pilot_cells_are_20_problems_times_11_languages_and_out_dir_is_guarded():
    cs = nm.cells("pilot")
    assert len(cs) == 220 and len({p for p, _ in cs}) == 20
    assert len(nm.cells("full")) == 2750
