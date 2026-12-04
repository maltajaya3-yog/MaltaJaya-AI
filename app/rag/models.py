from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class RagSourceItem(BaseModel):
    chunk_id: str
    section_title: str
    score: float


class MatchedProductItem(BaseModel):
    sku_code: str
    name: str
    variant_label: str
    size_label: str
    display_label: Optional[str] = None
    availability_band: str
    availability_text: str


class AssistantQueryResult(BaseModel):
    query: str
    refused_out_of_context: bool
    detected_intent: str
    intent_confidence: float
    routed_to: str
    answer: str
    provider: str
    is_fallback: bool
    whatsapp_handoff_url: Optional[str] = None
    matched_products: List[MatchedProductItem] = Field(default_factory=list)
    sources: List[RagSourceItem] = Field(default_factory=list)
    escalation_analysis: Optional[Dict[str, Any]] = None
