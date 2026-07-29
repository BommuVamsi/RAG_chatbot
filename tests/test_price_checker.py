# To run: pytest tests/test_price_checker.py

import pytest
from unittest.mock import AsyncMock, MagicMock
from app.verification.price_checker import verify_prices

@pytest.mark.asyncio
async def test_correct_price_passes():
    mock_db = AsyncMock()
    mock_result = MagicMock()
    mock_result.fetchall.return_value = [(220.0,), (140.0,), (110.0,)]
    mock_db.execute.return_value = mock_result
    passed, reason = await verify_prices("Mango pickle 500g costs Rs.220", mock_db)
    assert passed is True

@pytest.mark.asyncio
async def test_wrong_price_fails():
    mock_db = AsyncMock()
    mock_result = MagicMock()
    mock_result.fetchall.return_value = [(220.0,), (140.0,)]
    mock_db.execute.return_value = mock_result
    passed, reason = await verify_prices("Mango pickle costs Rs.999", mock_db)
    assert passed is False

@pytest.mark.asyncio
async def test_no_price_mentioned_passes():
    mock_db = AsyncMock()
    passed, reason = await verify_prices("Yes, we have mango pickle in stock.", mock_db)
    assert passed is True
    assert reason == "no_prices_mentioned"