import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "evaluation"))

from eval_dataset import EVAL_DATASET
from keywords import count_keyword_hits


def test_every_question_has_the_fields_both_evaluations_read():
    for entry in EVAL_DATASET:
        assert {"question", "expected_keywords", "expected_source"} <= entry.keys()


def test_keyword_must_start_a_word():
    assert count_keyword_hits(["Udio"], "2,780 hours of audio") == 0
    assert count_keyword_hits(["Udio", "ABC GPT2"], "Suno, udio and ABC GPT2.") == 2
