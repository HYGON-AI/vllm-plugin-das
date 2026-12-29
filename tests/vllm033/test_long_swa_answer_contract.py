"""Check that reasoning cannot satisfy or corrupt the final-answer gate."""
from pathlib import Path
import runpy


valid=runpy.run_path(str(Path(__file__).resolve().parents[2]/
    'experiments/hy4_four4/resume22/validate_long_swa.py'))['answer_pass']
LIST=','.join(map(str,range(1,33)))


def response(text,finish='stop',tokens=128):
    return dict(choices=[dict(text=text,finish_reason=finish)],
                usage=dict(completion_tokens=tokens))


def test_reasoning_mentions_are_not_part_of_the_final_list():
    assert valid(response('Need integers 1 through 32, not 512.</think:opensource>'+LIST))
    assert valid(response(LIST))


def test_a_correct_list_in_reasoning_cannot_hide_an_incorrect_final_answer():
    assert not valid(response(LIST+'</think:opensource>1,2,3'))
    assert not valid(response('wrong final answer'))
    assert not valid(response(''))


def test_truncated_or_short_generation_does_not_pass():
    assert not valid(response(LIST,finish='length'))
    assert not valid(response(LIST,tokens=1))


def test_unrecognized_reasoning_marker_is_not_silently_stripped():
    assert not valid(response('1 and 32</unknown>'+LIST))
