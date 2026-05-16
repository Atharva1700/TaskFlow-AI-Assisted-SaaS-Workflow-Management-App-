"""
schemas.py
----------
Pydantic request/response models for the TaskFlow API.
All models include field validation, examples, and documentation.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Literal
from pydantic import BaseModel, Field, field_validator
from datetime import datetime


# ─── Shared / Base ────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    models: Dict[str, str]


# ─── Task Classification (BERT) ───────────────────────────────────────────────

class ClassifyRequest(BaseModel):
    title: str = Field(..., min_length=3, max_length=255, description="Task title")
    description: str = Field(
        default="", max_length=5000, description="Task body/description"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "title": "Auth tokens expire after 30min causing user logouts",
                "description": (
                    "Users are being logged out unexpectedly. Traced to JWT expiry "
                    "being set to 1800s. Should extend to 86400s with refresh token support."
                ),
            }
        }
    }


class ClassifyResponse(BaseModel):
    label: Literal["feature", "bug", "research", "admin", "blocker"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: Dict[str, float]
    processing_time_ms: float


class BatchClassifyRequest(BaseModel):
    tasks: List[ClassifyRequest] = Field(..., min_length=1, max_length=100)


class BatchClassifyResponse(BaseModel):
    results: List[ClassifyResponse]
    total_tasks: int
    processing_time_ms: float


# ─── Priority Prediction (Ensemble) ──────────────────────────────────────────

class TaskContext(BaseModel):
    """Contextual features needed for priority prediction."""

    title: str
    description: str = ""

    # Workload
    assignee_load_index: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description="Assignee capacity utilization (0=free, 1=fully loaded)"
    )
    team_capacity_ratio: float = Field(
        default=1.0, ge=0.0,
        description="Current throughput / historical average throughput"
    )

    # Graph
    blocker_count: int = Field(default=0, ge=0, description="Tasks this is blocking")
    dependency_depth: int = Field(default=0, ge=0, description="Upstream chain length")
    dependents_count: int = Field(default=0, ge=0)

    # Time
    days_to_deadline: float = Field(
        default=14.0, description="Days until due date (negative = overdue)"
    )
    sprint_position_ratio: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description="Position within sprint (0=start, 1=end)"
    )
    historical_delay_ratio: float = Field(
        default=0.2, ge=0.0, le=1.0,
        description="Fraction of past tasks by assignee delivered late"
    )

    # Metadata
    has_code_snippet: bool = False
    mention_count: int = Field(default=0, ge=0)
    comment_count: int = Field(default=0, ge=0)
    label_count: int = Field(default=0, ge=0)


class PrioritizeRequest(BaseModel):
    task: TaskContext
    include_explanation: bool = Field(
        default=False,
        description="If true, GPT-4 generates a plain-English explanation"
    )


class PrioritizeResponse(BaseModel):
    priority: Literal["Low", "Medium", "High", "Critical"]
    confidence: float
    probabilities: Dict[str, float]
    explanation: Optional[PriorityExplanationSchema] = None
    processing_time_ms: float


class PriorityExplanationSchema(BaseModel):
    headline: str
    factors: List[str]
    recommendation: str


# ─── Combined Analysis ────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    task: TaskContext

    model_config = {
        "json_schema_extra": {
            "example": {
                "task": {
                    "title": "Implement OAuth2 PKCE flow for mobile clients",
                    "description": "Mobile apps need secure auth without client secrets.",
                    "assignee_load_index": 0.7,
                    "blocker_count": 2,
                    "days_to_deadline": 5,
                    "sprint_position_ratio": 0.8,
                }
            }
        }
    }


class AnalyzeResponse(BaseModel):
    task_type: str
    type_confidence: float
    priority: str
    priority_confidence: float
    combined_risk_score: float = Field(
        ..., ge=0.0, le=1.0,
        description="Composite risk signal (0=safe, 1=high risk)"
    )
    alerts: List[str] = Field(
        default_factory=list,
        description="Auto-detected flags: overdue, overloaded, blocking many, etc."
    )
    processing_time_ms: float


# ─── Workflow Generation (GPT-4) ──────────────────────────────────────────────

class WorkflowGenerateRequest(BaseModel):
    project_brief: str = Field(
        ..., min_length=50, max_length=5000,
        description="Free-text description of the work to be planned"
    )
    team_context: Optional[str] = Field(
        default=None, max_length=500,
        description="Optional team size/skills context"
    )
    max_tasks: int = Field(default=10, ge=3, le=20)


class WorkBreakdownItemSchema(BaseModel):
    title: str
    description: str
    estimated_hours: float
    suggested_type: str
    suggested_priority: str
    dependencies: List[str]


class WorkflowGenerateResponse(BaseModel):
    tasks: List[WorkBreakdownItemSchema]
    task_count: int
    processing_time_ms: float


# ─── Standup ─────────────────────────────────────────────────────────────────

class StandupRequest(BaseModel):
    team_member: str
    completed_tasks: List[str] = Field(default_factory=list, max_length=20)
    in_progress_tasks: List[str] = Field(default_factory=list, max_length=20)
    blockers: List[str] = Field(default_factory=list, max_length=10)


class StandupResponse(BaseModel):
    yesterday: List[str]
    today: List[str]
    blockers: List[str]
    risk_flag: bool
    risk_note: Optional[str] = None
    processing_time_ms: float
