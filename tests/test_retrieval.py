# Tests that the retrieval pipeline returns relevant results
# and correctly handles empty/low-score results.
#To run: pytest tests/test_retrieval.py

import pytest
from unittest.mock import patch, MagicMock


def make_pinecone_result(score: float, text: str, product_id: str = "prod-0001"):
    return {
        "id":       f"product_{product_id}_500g",
        "score":    score,
        "metadata": {
            "text":         text,
            "type":         "product_variant",
            "product_id":   product_id,
            "product_name": "Andhra Mango Pickle",
            "weight_grams": 500,
            "price":        220.0,
            "in_stock":     True,
        },
    }


@pytest.mark.asyncio
async def test_retrieve_returns_results_above_threshold():
    """Documents above PINECONE_MIN_SCORE should be returned."""
    mock_result = {
        "matches": [
            make_pinecone_result(0.92, "Andhra Mango Pickle 500g Rs.220 in stock"),
            make_pinecone_result(0.85, "Mango pickle overview"),
        ]
    }

    with patch("app.retrieval.pinecone_store.get_index") as mock_get:
        mock_index = MagicMock()
        mock_index.query.return_value = mock_result
        mock_get.return_value = mock_index

        from app.retrieval.pinecone_store import retrieve
        results = await retrieve([0.1] * 768)

    assert len(results) == 2
    assert results[0]["score"] == 0.92
    assert "text" in results[0]


@pytest.mark.asyncio
async def test_retrieve_filters_low_scores():
    """Documents below PINECONE_MIN_SCORE (0.75) should be excluded."""
    mock_result = {
        "matches": [
            make_pinecone_result(0.92, "Relevant result"),
            make_pinecone_result(0.60, "Weakly related result"),
            make_pinecone_result(0.45, "Irrelevant result"),
        ]
    }

    with patch("app.retrieval.pinecone_store.get_index") as mock_get:
        mock_index = MagicMock()
        mock_index.query.return_value = mock_result
        mock_get.return_value = mock_index

        from app.retrieval.pinecone_store import retrieve
        results = await retrieve([0.1] * 768)

    # Only the 0.92 result should pass (0.60 and 0.45 are below 0.75)
    assert len(results) == 1
    assert results[0]["score"] == 0.92


@pytest.mark.asyncio
async def test_retrieve_returns_empty_on_no_matches():
    """Empty Pinecone result should return empty list, not raise."""
    mock_result = {"matches": []}

    with patch("app.retrieval.pinecone_store.get_index") as mock_get:
        mock_index = MagicMock()
        mock_index.query.return_value = mock_result
        mock_get.return_value = mock_index

        from app.retrieval.pinecone_store import retrieve
        results = await retrieve([0.1] * 768)

    assert results == []


@pytest.mark.asyncio
async def test_retrieve_returns_empty_on_pinecone_failure():
    """Pinecone exception should return empty list, not propagate."""
    with patch("app.retrieval.pinecone_store.get_index") as mock_get:
        mock_index = MagicMock()
        mock_index.query.side_effect = Exception("Pinecone connection timeout")
        mock_get.return_value = mock_index

        from app.retrieval.pinecone_store import retrieve
        results = await retrieve([0.1] * 768)

    # Should NOT raise — returns empty list (caller handles Outcome 3)
    assert results == []
