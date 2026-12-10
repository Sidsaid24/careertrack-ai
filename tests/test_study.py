from datetime import date

import pytest

from study import StudySession, create_session


def test_create_session():
    session = create_session(" Циклы ", "2024-02-29", "25")
    assert session == StudySession("Циклы", date(2024, 2, 29), 25)


@pytest.mark.parametrize(
    "topic, session_date, duration",
    [
        (" ", "2026-12-11", "25"),
        ("Циклы", "2026-02-29", "25"),
        ("Циклы", "20261211", "25"),
        ("Циклы", "2026-12-11", "0"),
        ("Циклы", "2026-12-11", "-5"),
        ("Циклы", "2026-12-11", "1.5"),
        ("Циклы", "2026-12-11", "abc"),
    ],
)
def test_reject_invalid_input(topic, session_date, duration):
    with pytest.raises(ValueError):
        create_session(topic, session_date, duration)
