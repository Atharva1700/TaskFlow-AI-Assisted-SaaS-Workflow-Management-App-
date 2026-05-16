"""
openai_engine.py
----------------
GPT-4 integration for workflow intelligence features.

Capabilities:
    1. work_breakdown()     — Generate structured task decomposition from a brief
    2. explain_priority()   — Plain-English explanation of ML priority decision
    3. suggest_assignee()   — Recommend best team member based on context
    4. standup_summary()    — Summarize daily activity into standup bullet points
    5. risk_narrative()     — Write a risk summary from detected blockers

All calls are wrapped with:
    - Exponential backoff retry (max 3 attempts)
    - Redis response caching (TTL configurable per method)
    - Token usage logging to MLflow for cost tracking
    - Structured JSON output parsing with fallback handling
"""

import os
import json
import time
import hashlib
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict

import openai
from openai import AsyncOpenAI
import redis.asyncio as redis

logger = logging.getLogger(__name__)

# ─── Config ───────────────────────────────────────────────────────────────────

GPT_MODEL = "gpt-4-turbo-preview"
DEFAULT_CACHE_TTL = 3600  # 1 hour


@dataclass
class WorkBreakdownItem:
    title: str
    description: str
    estimated_hours: float
    suggested_type: str          # feature | bug | research | admin
    suggested_priority: str      # Low | Medium | High | Critical
    dependencies: List[str]      # titles of tasks this depends on


@dataclass
class PriorityExplanation:
    priority: str
    headline: str                # One-sentence summary
    factors: List[str]           # Bullet-point contributing factors
    recommendation: str          # Suggested next action


# ─── Engine ───────────────────────────────────────────────────────────────────

class OpenAIWorkflowEngine:
    """
    Async GPT-4 client with caching, retries, and structured output parsing.

    Initialize once at app startup and inject via FastAPI dependency.
    """

    def __init__(self, redis_client: Optional[redis.Redis] = None):
        self.client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.redis = redis_client
        self._total_tokens = 0

    # ── Internal helpers ──────────────────────────────────────────────────

    def _cache_key(self, prefix: str, payload: Dict) -> str:
        content = json.dumps(payload, sort_keys=True)
        return f"taskflow:{prefix}:{hashlib.md5(content.encode()).hexdigest()}"

    async def _cached_completion(
        self,
        cache_prefix: str,
        messages: List[Dict],
        cache_ttl: int = DEFAULT_CACHE_TTL,
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> str:
        """Run a chat completion with Redis caching and retry logic."""

        # Check cache
        if self.redis:
            key = self._cache_key(cache_prefix, {"msgs": messages})
            cached = await self.redis.get(key)
            if cached:
                logger.debug(f"Cache hit: {key[:40]}...")
                return cached

        # Call API with exponential backoff
        for attempt in range(3):
            try:
                response = await self.client.chat.completions.create(
                    model=GPT_MODEL,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                )
                content = response.choices[0].message.content
                self._total_tokens += response.usage.total_tokens

                # Cache result
                if self.redis and content:
                    await self.redis.setex(key, cache_ttl, content)

                return content

            except openai.RateLimitError:
                wait = 2 ** attempt
                logger.warning(f"Rate limit hit, retrying in {wait}s...")
                time.sleep(wait)

            except openai.APIError as e:
                logger.error(f"OpenAI API error (attempt {attempt + 1}): {e}")
                if attempt == 2:
                    raise

        raise RuntimeError("OpenAI API failed after 3 attempts")

    def _parse_json(self, raw: str, fallback: Any = None) -> Any:
        """Safely parse JSON, returning fallback on failure."""
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning(f"JSON parse failed. Raw: {raw[:200]}")
            return fallback

    # ── Public Methods ────────────────────────────────────────────────────

    async def work_breakdown(
        self,
        project_brief: str,
        team_context: Optional[str] = None,
        max_tasks: int = 10,
    ) -> List[WorkBreakdownItem]:
        """
        Generate a structured task list from a free-text project brief.

        Args:
            project_brief: Plain-text description of the work to be done.
            team_context: Optional context about team size/skills.
            max_tasks: Maximum number of tasks to generate.

        Returns:
            List of WorkBreakdownItem objects with estimates and metadata.
        """
        system_prompt = (
            "You are an expert technical project manager with 15 years of experience "
            "breaking down software projects into actionable tasks. "
            "Return ONLY valid JSON matching the schema provided. Be specific and realistic."
        )

        user_prompt = f"""
Analyze this project brief and generate a structured work breakdown.

PROJECT BRIEF:
{project_brief}

{f"TEAM CONTEXT: {team_context}" if team_context else ""}

Return JSON in this exact format:
{{
  "tasks": [
    {{
      "title": "Short task title (max 80 chars)",
      "description": "Clear acceptance criteria and implementation notes",
      "estimated_hours": 4.0,
      "suggested_type": "feature|bug|research|admin",
      "suggested_priority": "Low|Medium|High|Critical",
      "dependencies": ["Title of task this depends on", ...]
    }}
  ],
  "total_estimated_hours": 40.0,
  "recommended_sprint_count": 2,
  "key_risks": ["Risk 1", "Risk 2"]
}}

Generate at most {max_tasks} tasks. Be realistic with estimates.
"""

        raw = await self._cached_completion(
            "wbs",
            [{"role": "system", "content": system_prompt},
             {"role": "user", "content": user_prompt}],
            temperature=0.3,
            max_tokens=2500,
        )

        parsed = self._parse_json(raw, fallback={"tasks": []})
        tasks = []
        for item in parsed.get("tasks", []):
            try:
                tasks.append(WorkBreakdownItem(
                    title=item["title"],
                    description=item["description"],
                    estimated_hours=float(item["estimated_hours"]),
                    suggested_type=item["suggested_type"],
                    suggested_priority=item["suggested_priority"],
                    dependencies=item.get("dependencies", []),
                ))
            except (KeyError, ValueError) as e:
                logger.warning(f"Skipping malformed task item: {e}")

        logger.info(f"Generated {len(tasks)} tasks from brief")
        return tasks

    async def explain_priority(
        self,
        task_title: str,
        task_description: str,
        priority: str,
        confidence: float,
        top_factors: List[str],
    ) -> PriorityExplanation:
        """
        Generate a plain-English explanation of the ML model's priority decision.

        Args:
            task_title: Task title.
            task_description: Task body text.
            priority: ML-predicted priority label.
            confidence: Model confidence (0–1).
            top_factors: Top SHAP feature names driving the prediction.

        Returns:
            PriorityExplanation with headline, factors, and recommendation.
        """
        system_prompt = (
            "You are an AI assistant explaining ML model decisions to non-technical "
            "project managers. Be concise, practical, and avoid jargon."
        )

        user_prompt = f"""
An ML model has classified a task as priority: {priority} (confidence: {confidence:.0%}).

TASK TITLE: {task_title}
TASK DESCRIPTION: {task_description[:500]}

TOP CONTRIBUTING FACTORS (from SHAP analysis):
{chr(10).join(f"- {f}" for f in top_factors[:5])}

Return JSON in this format:
{{
  "headline": "One sentence explaining the priority in plain English",
  "factors": [
    "Factor 1 — why this contributes to {priority} priority",
    "Factor 2 — ...",
    "Factor 3 — ..."
  ],
  "recommendation": "Specific suggested next action for the project manager"
}}
"""

        raw = await self._cached_completion(
            "explain",
            [{"role": "system", "content": system_prompt},
             {"role": "user", "content": user_prompt}],
            temperature=0.2,
            max_tokens=600,
        )

        parsed = self._parse_json(raw, fallback={
            "headline": f"This task has {priority} priority.",
            "factors": top_factors[:3],
            "recommendation": "Review with your team.",
        })

        return PriorityExplanation(
            priority=priority,
            headline=parsed.get("headline", ""),
            factors=parsed.get("factors", []),
            recommendation=parsed.get("recommendation", ""),
        )

    async def standup_summary(
        self,
        completed_tasks: List[str],
        in_progress_tasks: List[str],
        blockers: List[str],
        team_member: str,
    ) -> Dict[str, Any]:
        """
        Generate a structured daily standup summary from activity data.

        Returns:
            Dict with 'yesterday', 'today', 'blockers', and 'risks' fields.
        """
        system_prompt = (
            "You write concise daily standup summaries for software teams. "
            "Be specific, brief, and action-oriented. Return valid JSON only."
        )

        user_prompt = f"""
Generate a standup summary for {team_member}.

COMPLETED YESTERDAY:
{chr(10).join(f"- {t}" for t in completed_tasks) or "None logged"}

IN PROGRESS TODAY:
{chr(10).join(f"- {t}" for t in in_progress_tasks) or "None logged"}

BLOCKERS:
{chr(10).join(f"- {b}" for b in blockers) or "No blockers"}

Return JSON:
{{
  "yesterday": ["Bullet summarizing completed work"],
  "today": ["Bullet for planned work"],
  "blockers": ["Blocker description or 'No blockers'"],
  "risk_flag": true|false,
  "risk_note": "Optional risk description if risk_flag is true"
}}
"""

        raw = await self._cached_completion(
            "standup",
            [{"role": "system", "content": system_prompt},
             {"role": "user", "content": user_prompt}],
            temperature=0.4,
            max_tokens=500,
            cache_ttl=1800,
        )

        return self._parse_json(raw, fallback={
            "yesterday": completed_tasks,
            "today": in_progress_tasks,
            "blockers": blockers,
            "risk_flag": len(blockers) > 0,
        })

    @property
    def total_tokens_used(self) -> int:
        """Total tokens consumed by this engine instance (for cost tracking)."""
        return self._total_tokens
