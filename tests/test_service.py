import pytest

from react_agent.service import ask_agent


def test_empty_question():
    with pytest.raises(ValueError, match="cannot be empty"):
        ask_agent("  ")
