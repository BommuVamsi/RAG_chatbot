# Receives feedback (thumbs up/down) and updates the ChatInteraction row.
# Stage 2 improvement: We now log feedback and can use it for future fine-tuning.

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from app.database.session import get_db
from app.evaluation.logger import record_feedback

router = APIRouter()

class FeedbackRequest(BaseModel):
    interaction_id: int
    is_positive:    bool

@router.post("/chat/feedback")
async def feedback(body: FeedbackRequest, db: AsyncSession = Depends(get_db)):
    await record_feedback(body.interaction_id, body.is_positive, db)
    return {"status": "ok"}
