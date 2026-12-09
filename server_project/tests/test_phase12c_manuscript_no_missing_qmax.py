from phase12c_helpers import manuscript_text


def test_manuscript_has_no_missing_qmax_statement():
    text = manuscript_text().lower()
    forbidden = [
        "exact numerical q_max value for each fold is not present",
        "unable to recover q_max",
        "local archive missing qmax",
        "absent from the local manuscript archive",
    ]
    assert not any(phrase in text for phrase in forbidden)
    assert "tab:qmax_values" in text
