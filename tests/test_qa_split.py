from nlp_project.data.qa_split import find_qa_boundary, split_call


def _turns():
    return [
        {
            "speaker": "Operator",
            "text": "Welcome. After the speakers' remarks, there will be a "
            "question-and-answer session.",
        },
        {"speaker": "Jane Doe", "text": "Revenue grew 10% this quarter."},
        {"speaker": "Operator", "text": "Our first question comes from Bob Smith."},
        {"speaker": "Bob Smith", "text": "Can you discuss margins?"},
        {"speaker": "Jane Doe", "text": "Margins expanded on pricing."},
    ]


def test_intro_announcement_is_not_the_boundary() -> None:
    assert find_qa_boundary(_turns()) == (2, "operator_transition")


def test_split_drops_operator_turns() -> None:
    result = split_call(_turns())
    assert result.prepared_text == "Revenue grew 10% this quarter."
    assert result.qa_text == "Can you discuss margins?\nMargins expanded on pricing."
    assert result.status == "ok"


def test_missing_boundary_is_flagged() -> None:
    turns = [{"speaker": "CEO", "text": "Results were strong."}]
    assert split_call(turns).status == "no_boundary"
