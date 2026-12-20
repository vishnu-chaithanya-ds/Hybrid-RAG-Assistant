import pytest

from rag.exceptions import InvalidQueryError
from rag.rag_chain import validate_question


def test_strips_and_cleans():
    assert validate_question("  hello\x00 world \n") == "hello world"


@pytest.mark.parametrize("bad", ["", "   ", None, 123])
def test_rejects_bad_input(bad):
    with pytest.raises(InvalidQueryError):
        validate_question(bad)


def test_rejects_too_long():
    with pytest.raises(InvalidQueryError):
        validate_question("a" * 501, max_length=500)
