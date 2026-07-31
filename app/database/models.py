# SQLAlchemy ORM models. Each class maps to one database table.
# WHY ORM: Prevents SQL injection. Readable code. Auto-generates queries.

from sqlalchemy import String, Boolean, Integer, Numeric, Text, ARRAY, ForeignKey, UniqueConstraint
from sqlalchemy import DateTime, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from datetime import datetime
from .base import Base


class Product(Base):
    __tablename__ = "products"

    id:            Mapped[str]      = mapped_column(String(50),  primary_key=True)
    name:          Mapped[str]      = mapped_column(String(255), nullable=False)
    slug:          Mapped[str]      = mapped_column(String(300), unique=True, nullable=False)
    tagline:       Mapped[str|None] = mapped_column(String(500))
    category:      Mapped[str|None] = mapped_column(String(100))
    is_veg:        Mapped[bool]     = mapped_column(Boolean, default=True)
    is_active:     Mapped[bool]     = mapped_column(Boolean, default=True)
    is_featured:   Mapped[bool]     = mapped_column(Boolean, default=False)
    is_bestseller: Mapped[bool]     = mapped_column(Boolean, default=False)
    is_new:        Mapped[bool]     = mapped_column(Boolean, default=False)
    description:   Mapped[str|None] = mapped_column(Text)
    ingredients:   Mapped[str|None] = mapped_column(Text)
    shelf_life:    Mapped[str|None] = mapped_column(Text)
    storage:       Mapped[str|None] = mapped_column(Text)
    created_at:    Mapped[datetime] = mapped_column(DateTime(timezone=True),server_default=func.now())
    updated_at:    Mapped[datetime] = mapped_column(DateTime(timezone=True),server_default=func.now(),onupdate=func.now())

    variants: Mapped[list["ProductVariant"]] = relationship(back_populates="product", cascade="all, delete-orphan"
    )


class ProductVariant(Base):
    __tablename__ = "product_variants"
    __table_args__ = (UniqueConstraint('product_id', 'weight_grams', name='uq_product_weight'),)

    id:           Mapped[str]      = mapped_column(String(50), primary_key=True)
    product_id:   Mapped[str]      = mapped_column(String(50), ForeignKey("products.id", ondelete="CASCADE"), nullable=False)
    weight_grams: Mapped[int]      = mapped_column(Integer,    nullable=False)
    price:        Mapped[float]    = mapped_column(Numeric(10, 2), nullable=False)
    in_stock:     Mapped[bool]     = mapped_column(Boolean, default=True)
    updated_at:   Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(),onupdate=func.now())

    product: Mapped["Product"] = relationship(back_populates="variants")


class ChatInteraction(Base):
    __tablename__ = "chat_interactions"

    id:                 Mapped[int]       = mapped_column(Integer, primary_key=True,autoincrement=True)
    session_id:         Mapped[str]       = mapped_column(String(100), nullable=False)
    question:           Mapped[str]       = mapped_column(Text, nullable=False)
    answer:             Mapped[str]       = mapped_column(Text, nullable=False)  
    outcome:            Mapped[str]       = mapped_column(String(20), nullable=False) # 'answered' | 'abstained' | 'unavailable' | 'blocked'
    retrieval_score:    Mapped[float|None] = mapped_column(Numeric(5, 3))  # 0.0 to 1.0  (highest Pinecone similarity score)
    retrieved_doc_ids:  Mapped[list[str]|None] = mapped_column(ARRAY(Text))  # which Pinecone doc IDs were used
    latency_ms:         Mapped[int|None]  = mapped_column(Integer) # time from request start to response end
    price_check_passed: Mapped[bool|None] = mapped_column(Boolean) # whether the price/stock was verified against Neon DB before sending the answer
    feedback:           Mapped[str|None]  = mapped_column(String(10)) # 'positive' | 'negative' | NULL
    created_at:         Mapped[datetime]  = mapped_column(DateTime(timezone=True),server_default=func.now())


class AuditLog(Base):
    __tablename__ = "audit_log"

    id:          Mapped[int]      = mapped_column(Integer, primary_key=True,autoincrement=True)
    action:      Mapped[str]      = mapped_column(String(100), nullable=False)
    entity_type: Mapped[str|None] = mapped_column(String(50))
    entity_id:   Mapped[str|None] = mapped_column(String(100))
    payload:     Mapped[dict|None] = mapped_column(JSONB)
    created_at:  Mapped[datetime] = mapped_column(DateTime(timezone=True),server_default=func.now())
