"""Pydantic request schemas for the BackProof FastAPI backend."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class BriefParseRequest(BaseModel):
    brief_text: str = Field(..., min_length=1, max_length=5000, description="Plain-English campaign brief.")


class PlanRequest(BaseModel):
    candidates: list[dict[str, Any]] = Field(..., max_length=500, description="Pre-scored creator candidate objects.")
    budget_inr: int | None = Field(default=None, gt=0, le=1_000_000_000, description="Campaign budget in INR.")
    profile: str = Field(default="Balanced", max_length=32, description="Cautious | Balanced | Bold")


class ExplainDisagreementsRequest(BaseModel):
    plan: dict[str, Any]


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    candidates: list[dict[str, Any]] = Field(..., max_length=500)
    current_plan: dict[str, Any]
    current_budget_inr: int = Field(..., gt=0, le=1_000_000_000)
    current_profile: str = Field(default="Balanced", max_length=32)


class ApprovePlanRequest(BaseModel):
    plan: dict[str, Any]


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=8, max_length=256)
    name: str = Field(default="", max_length=120)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=1, max_length=256)


class SavePlanRequest(BaseModel):
    title: str = Field(default="", max_length=200)
    brief_text: str = Field(default="", max_length=5000)
    parsed_brief: dict[str, Any] | None = None
    budget_inr: int = Field(..., gt=0, le=1_000_000_000)
    profile: str = Field(default="Balanced", max_length=32)
    candidates: list[dict[str, Any]] = Field(default_factory=list, max_length=500)
    plan: dict[str, Any] | None = None
    approved_at_utc: str | None = Field(default=None, max_length=64)
