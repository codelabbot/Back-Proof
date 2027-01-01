"""Pydantic request schemas for the BackProof FastAPI backend."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class BriefParseRequest(BaseModel):
    brief_text: str = Field(..., min_length=1, description="Plain-English campaign brief.")


class PlanRequest(BaseModel):
    candidates: list[dict[str, Any]] = Field(..., description="Pre-scored creator candidate objects.")
    budget_inr: int | None = Field(default=None, gt=0, description="Campaign budget in INR.")
    profile: str = Field(default="Balanced", description="Cautious | Balanced | Bold")


class ExplainDisagreementsRequest(BaseModel):
    plan: dict[str, Any]


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    candidates: list[dict[str, Any]]
    current_plan: dict[str, Any]
    current_budget_inr: int = Field(..., gt=0)
    current_profile: str = Field(default="Balanced")


class ApprovePlanRequest(BaseModel):
    plan: dict[str, Any]


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5)
    password: str = Field(..., min_length=8)
    name: str = Field(default="")


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5)
    password: str = Field(..., min_length=1)


class SavePlanRequest(BaseModel):
    title: str = Field(default="")
    brief_text: str = Field(default="")
    parsed_brief: dict[str, Any] | None = None
    budget_inr: int = Field(..., gt=0)
    profile: str = Field(default="Balanced")
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    plan: dict[str, Any] | None = None
    approved_at_utc: str | None = None
