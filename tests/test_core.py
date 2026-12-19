import pytest
from rag.chunking import chunk_pages
from rag.parsers import extract


def test_chunks_and_overlap():
    result = chunk_pages([(2, "one two three four five six")], 4, 2)
    assert result[0]["content"] == "one two three four"
    assert result[1]["content"] == "three four five six"
    assert result[0]["page_number"] == 2
    assert result[1]["chunk_index"] == 2


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_pages([(None, "hello")], 5, 5)


def test_empty_file():
    with pytest.raises(ValueError):
        extract("a.txt", b"")


def test_txt():
    assert extract("a.txt", b"Hello world") == [(None, "Hello world")]
