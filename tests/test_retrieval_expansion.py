from unittest.mock import MagicMock, patch

from app.retrieval import (
    fetch_adjacent_neighbors,
    fetch_forward_neighbors,
    expand_symmetric_neighbors,
    expand_forward_neighbors,
)


def make_chunk(chunk_id, document_id, start, end, text):
    return {
        "id": chunk_id,
        "document_id": document_id,
        "source": "test.pdf",
        "text": text,
        "page_numbers": [1],
        "start_offset": start,
        "end_offset": end,
        "cosine_distance": 0.2,
    }


@patch("app.retrieval.get_connection")
def test_fetches_previous_and_next_neighbors(mock_connection):
    seed = make_chunk(10, 1, 1200, 1700, "seed text")

    previous = (9, 1, "test.pdf", "previous text", [1], 800, 1300)

    next_chunk = (11, 1, "test.pdf", "next text", [1], 1600, 2100)

    connection = MagicMock()
    cursor = MagicMock()

    mock_connection.return_value.__enter__.return_value = connection
    connection.cursor.return_value.__enter__.return_value = cursor

    cursor.fetchall.return_value = [previous, next_chunk]

    neighbors = fetch_adjacent_neighbors([seed])

    offsets = {chunk["start_offset"] for chunk in neighbors}

    assert offsets == {800, 1600}
    assert len(neighbors) == 2


@patch("app.retrieval.get_connection")
def test_does_not_fetch_existing_seed_chunks(mock_connection):
    seed1 = make_chunk(10, 1, 1200, 1700, "seed 1")
    seed2 = make_chunk(11, 1, 1600, 2100, "seed 2")

    connection = MagicMock()
    cursor = MagicMock()

    mock_connection.return_value.__enter__.return_value = connection
    connection.cursor.return_value.__enter__.return_value = cursor

    cursor.fetchall.return_value = []

    fetch_adjacent_neighbors([seed1, seed2])

    executed_sql = cursor.execute.call_args

    assert executed_sql is not None

    # The shared offset 1600 must not be queried as a neighbor.
    assert 1600 not in executed_sql.args[1]


@patch("app.retrieval.get_connection")
def test_deduplicates_shared_neighbor(mock_connection):
    seed1 = make_chunk(10, 1, 1200, 1700, "seed 1")
    seed2 = make_chunk(11, 1, 2000, 2500, "seed 2")

    shared_neighbor = (15, 1, "test.pdf", "shared text", [1], 1600, 2100)

    connection = MagicMock()
    cursor = MagicMock()

    mock_connection.return_value.__enter__.return_value = connection
    connection.cursor.return_value.__enter__.return_value = cursor

    cursor.fetchall.return_value = [shared_neighbor]

    neighbors = fetch_adjacent_neighbors([seed1, seed2])

    assert len(neighbors) == 1
    assert neighbors[0]["start_offset"] == 1600


@patch("app.retrieval.get_connection")
def test_handles_first_chunk_without_previous_neighbor(mock_connection):
    seed = make_chunk(10, 1, 0, 500, "first chunk")

    connection = MagicMock()
    cursor = MagicMock()

    mock_connection.return_value.__enter__.return_value = connection
    connection.cursor.return_value.__enter__.return_value = cursor

    cursor.fetchall.return_value = []

    neighbors = fetch_adjacent_neighbors([seed])

    assert all(chunk["start_offset"] >= 0 for chunk in neighbors)


@patch("app.retrieval.fetch_adjacent_neighbors")
def test_symmetric_expansion_merges_seed_and_neighbors(mock_fetch):
    seed = make_chunk(10, 1, 1200, 1700, "seed text")

    previous = make_chunk(9, 1, 800, 1300, "previous text")

    next_chunk = make_chunk(11, 1, 1600, 2100, "next text")

    previous["is_neighbor"] = True
    next_chunk["is_neighbor"] = True

    mock_fetch.return_value = [previous, next_chunk]

    expanded = expand_symmetric_neighbors([seed])

    assert len(expanded) == 1
    assert expanded[0]["start_offset"] == 800
    assert expanded[0]["end_offset"] == 2100
    assert set(expanded[0]["chunk_ids"]) == {9, 10, 11}


@patch("app.retrieval.get_connection")
def test_fetches_only_next_neighbor(mock_connection):
    seed = make_chunk(10, 1, 1200, 1700, "seed text")

    next_chunk = (11, 1, "test.pdf", "next text", [1], 1600, 2100)

    connection = MagicMock()
    cursor = MagicMock()

    mock_connection.return_value.__enter__.return_value = connection
    connection.cursor.return_value.__enter__.return_value = cursor

    cursor.fetchall.return_value = [next_chunk]

    neighbors = fetch_forward_neighbors([seed])

    assert len(neighbors) == 1
    assert neighbors[0]["start_offset"] == 1600
    assert neighbors[0]["is_neighbor"] is True


@patch("app.retrieval.fetch_forward_neighbors")
def test_forward_expansion_merges_seed_and_next_neighbor(mock_fetch):
    seed = make_chunk(10, 1, 1200, 1700, "seed text")

    next_chunk = make_chunk(11, 1, 1600, 2100, "next text")
    next_chunk["is_neighbor"] = True

    mock_fetch.return_value = [next_chunk]

    expanded = expand_forward_neighbors([seed])

    assert len(expanded) == 1
    assert expanded[0]["start_offset"] == 1200
    assert expanded[0]["end_offset"] == 2100
    assert set(expanded[0]["chunk_ids"]) == {10, 11}
    assert expanded[0]["neighbor_chunk_ids"] == [11]
