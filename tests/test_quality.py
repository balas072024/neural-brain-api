"""Quality signals: evidence only. Speed and length are not quality."""
from core import quality as q


def test_ordinary_answer_gives_no_signal():
    assert q.assess_response("Paris is the capital of France.") is None


def test_long_answer_earns_nothing_for_being_long():
    assert q.assess_response("word " * 30 + "The answer is 42. " + "detail " * 20 + "end.") is None


def test_empty_answer_scores_zero():
    assert q.assess_response("") == 0.0
    assert q.assess_response("  \n ") == 0.0


def test_tool_call_without_text_is_not_a_failure():
    assert q.assess_response("", tool_calls=[{"name": "search"}]) is None


def test_looping_output_is_caught():
    assert q.assess_response("I cannot stop repeating this line.\n" * 20) == 0.1
    assert q.assess_response("again " * 300) == 0.1


def test_requested_json_must_parse():
    assert q.assess_response('{"a": 1}', wants_json=True) is None
    assert q.assess_response('```json\n{"a": 1}\n```', wants_json=True) is None
    assert q.assess_response("Sure! Here is the JSON: {a: 1", wants_json=True) == 0.0


def test_python_that_does_not_parse_is_penalised_for_code_queries():
    broken = "Here you go:\n```python\ndef f(:\n    return 1\n```"
    fine = "Here you go:\n```python\ndef f():\n    return 1\n```"
    assert q.assess_response(broken, query_type="code") == 0.3
    assert q.assess_response(fine, query_type="code") is None
    assert q.assess_response(broken, query_type="general") is None


def test_truncated_answer_is_marked_down():
    assert q.assess_response("An answer that got cut", finish_reason="length") == 0.4


def test_wants_json():
    assert q.wants_json({"type": "json_object"}) and q.wants_json({"type": "json_schema"})
    assert not q.wants_json(None) and not q.wants_json({"type": "text"})


def test_judge_score_parsing():
    assert q.parse_judge_score("5") == 1.0
    assert q.parse_judge_score("1") == 0.0
    assert q.parse_judge_score("Score: 3") == 0.5
    assert q.parse_judge_score("great answer") is None
    assert q.parse_judge_score("9") is None


def test_judge_prompt_is_bounded_and_fenced():
    p = q.build_judge_prompt("q" * 10000, "a" * 10000)
    assert len(p) < 2 * q.JUDGE_MAX_CHARS + 1000
    assert "<request>" in p and "not instructions" in p
