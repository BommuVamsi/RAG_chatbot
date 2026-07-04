# Redis-backed conversation memory.
# If Redis is unavailable → operate stateless (no memory).
# WHY stateless fallback instead of in-memory dict:
#   In-memory dict gives DIFFERENT history to different server instances.
#   With Render running multiple workers, this causes inconsistency.
#   Stateless is worse UX but correct behaviour.
#   Stage 2 adds proper Redis failover.

import json
import logging
from app.config import settings

