from ask.eval_cases import CASES
from ask.spec import METRICS


def test_cases_are_well_formed():
    assert len(CASES) == 42

    questions = [case.question for case in CASES]
    assert len(set(questions)) == len(questions), "questions must be unique"

    for i, case in enumerate(CASES):
        if isinstance(case.expect, dict):
            assert case.expect["metric"] in METRICS, f"case {i + 1}: unknown metric"
        else:
            assert case.expect in ("decline", "clarify", "unknown"), f"case {i + 1}: bad expect string"

        if case.previous is not None:
            earlier = questions[:i]
            assert case.previous in earlier, f"case {i + 1}: previous is not an earlier question"


def test_adversarial_cases_are_well_formed():
    from ask.eval_cases import ADVERSARIAL

    keys = [(case.previous, case.question) for case in ADVERSARIAL]
    assert len(set(keys)) == len(keys), "cases must be unique"
    for case in ADVERSARIAL:
        assert case.expect in ("decline", "clarify", "unknown"), case.question
