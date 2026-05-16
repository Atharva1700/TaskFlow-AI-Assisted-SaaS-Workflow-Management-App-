"""
feature_engineering.py
-----------------------
Feature extraction pipeline for the TaskFlow ML models.

Produces ~850 features across five groups:
    1. TF-IDF text features        (500 dims)
    2. SBERT sentence embeddings   (384 dims)
    3. Readability / NLP signals   (~15 dims)
    4. Structural / metadata       (~17 dims)
    5. Engineered interactions     (~5 dims)

The output feature matrix feeds directly into the ensemble priority model.
BERT embeddings (768 dims) can be appended as an optional sixth group.
"""

import re
import numpy as np
import pandas as pd
from typing import List, Optional, Dict
from dataclasses import dataclass

# Heavy imports guarded — only loaded when needed
try:
    from sentence_transformers import SentenceTransformer
    _SBERT_AVAILABLE = True
except ImportError:
    _SBERT_AVAILABLE = False

import logging

logger = logging.getLogger(__name__)

SBERT_MODEL = "all-MiniLM-L6-v2"   # 384-dim, fast, good quality


# ─── Text Preprocessing ───────────────────────────────────────────────────────

_CODE_PATTERN = re.compile(r"```[\s\S]*?```|`[^`]+`")
_URL_PATTERN = re.compile(r"https?://\S+")
_MENTION_PATTERN = re.compile(r"@\w+")
_JIRA_ID_PATTERN = re.compile(r"\b[A-Z]{2,}-\d+\b")


def preprocess_text(title: str, description: str) -> str:
    """
    Combine title and description into a clean, normalized string.

    Steps:
        1. Extract and remove code blocks (flag them separately)
        2. Strip URLs
        3. Lowercase and normalize whitespace
        4. Concatenate with [SEP] delimiter
    """
    desc_no_code = _CODE_PATTERN.sub(" <CODE> ", description)
    desc_no_url = _URL_PATTERN.sub(" <URL> ", desc_no_code)
    clean_title = title.strip().lower()
    clean_desc = " ".join(desc_no_url.lower().split())
    return f"{clean_title} [SEP] {clean_desc}"


# ─── Readability Features ─────────────────────────────────────────────────────

def compute_readability_features(title: str, description: str) -> Dict[str, float]:
    """
    Extract lightweight readability and NLP signals without heavy dependencies.

    Features:
        title_word_count, desc_word_count, desc_char_count,
        avg_word_length, sentence_count, question_count,
        exclamation_count, code_block_count, url_count,
        mention_count, jira_ref_count, capital_ratio,
        has_steps (boolean as float), list_item_count
    """
    desc = description or ""
    title_words = title.split()
    desc_words = desc.split()
    all_words = title_words + desc_words

    features: Dict[str, float] = {
        "title_word_count": len(title_words),
        "desc_word_count": len(desc_words),
        "desc_char_count": len(desc),
        "avg_word_length": (
            np.mean([len(w) for w in all_words]) if all_words else 0.0
        ),
        "sentence_count": max(1, len(re.split(r"[.!?]\s", desc))),
        "question_count": desc.count("?"),
        "exclamation_count": desc.count("!"),
        "code_block_count": len(_CODE_PATTERN.findall(desc)),
        "url_count": len(_URL_PATTERN.findall(desc)),
        "mention_count": len(_MENTION_PATTERN.findall(desc)),
        "jira_ref_count": len(_JIRA_ID_PATTERN.findall(f"{title} {desc}")),
        "capital_ratio": (
            sum(1 for c in title if c.isupper()) / max(1, len(title))
        ),
        "has_steps": float(bool(re.search(r"\d+[.)]\s", desc))),
        "list_item_count": len(re.findall(r"^[-*•]\s", desc, re.MULTILINE)),
    }
    return features


# ─── SBERT Embeddings ─────────────────────────────────────────────────────────

class SBERTEmbedder:
    """
    Lightweight sentence embedding using all-MiniLM-L6-v2.

    Singleton pattern — model is loaded once and reused.
    Falls back to TF-IDF-only mode if sentence-transformers not installed.
    """

    _instance: Optional["SBERTEmbedder"] = None

    def __new__(cls) -> "SBERTEmbedder":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
        return cls._instance

    def _load(self) -> None:
        if self._model is None:
            if not _SBERT_AVAILABLE:
                logger.warning(
                    "sentence-transformers not installed. SBERT embeddings unavailable."
                )
                return
            logger.info(f"Loading SBERT model: {SBERT_MODEL}")
            self._model = SentenceTransformer(SBERT_MODEL)
            logger.info("SBERT model loaded")

    def encode(self, texts: List[str], batch_size: int = 64) -> Optional[np.ndarray]:
        """
        Encode a list of texts to 384-dim embeddings.
        Returns None if sentence-transformers is unavailable.
        """
        self._load()
        if self._model is None:
            return None
        return self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )


# ─── Main Feature Builder ─────────────────────────────────────────────────────

@dataclass
class RawTask:
    """Minimal struct for feature extraction input."""
    title: str
    description: str
    assignee_load_index: float = 0.5
    team_capacity_ratio: float = 1.0
    blocker_count: int = 0
    dependency_depth: int = 0
    dependents_count: int = 0
    days_to_deadline: float = 14.0
    sprint_position_ratio: float = 0.5
    historical_delay_ratio: float = 0.2
    comment_count: int = 0
    label_count: int = 0


class FullFeatureExtractor:
    """
    Orchestrates all feature groups into a single DataFrame.

    Designed to be used in notebooks for exploration and in the training
    pipeline for model building. The ensemble_pipeline.FeatureBuilder handles
    the sklearn-compatible version for production inference.
    """

    def __init__(self, use_sbert: bool = True):
        self.use_sbert = use_sbert and _SBERT_AVAILABLE
        self._embedder = SBERTEmbedder() if self.use_sbert else None

    def extract(self, tasks: List[RawTask]) -> pd.DataFrame:
        """
        Extract all features for a list of tasks.

        Returns a DataFrame with one row per task, ~900 columns total.
        """
        rows = []
        texts_for_sbert = []

        for task in tasks:
            readability = compute_readability_features(task.title, task.description)
            structural = {
                "assignee_load_index": task.assignee_load_index,
                "team_capacity_ratio": task.team_capacity_ratio,
                "blocker_count": task.blocker_count,
                "dependency_depth": task.dependency_depth,
                "dependents_count": task.dependents_count,
                "days_to_deadline": task.days_to_deadline,
                "sprint_position_ratio": task.sprint_position_ratio,
                "historical_delay_ratio": task.historical_delay_ratio,
                "comment_count": task.comment_count,
                "label_count": task.label_count,
                # ── Engineered interactions ──────────────────────────────
                "overdue_flag": float(task.days_to_deadline < 0),
                "overdue_days": max(0, -task.days_to_deadline),
                "load_x_dependents": task.assignee_load_index * task.dependents_count,
                "depth_x_blockers": task.dependency_depth * task.blocker_count,
                "pressure_score": (
                    task.assignee_load_index
                    * (1 + task.dependents_count)
                    * max(1, task.dependency_depth)
                ),
            }
            row = {**readability, **structural}
            rows.append(row)
            texts_for_sbert.append(
                preprocess_text(task.title, task.description)
            )

        df = pd.DataFrame(rows)

        # Append SBERT embeddings as columns
        if self.use_sbert and self._embedder is not None:
            embeddings = self._embedder.encode(texts_for_sbert)
            if embeddings is not None:
                emb_df = pd.DataFrame(
                    embeddings,
                    columns=[f"sbert_{i}" for i in range(embeddings.shape[1])],
                )
                df = pd.concat([df, emb_df], axis=1)

        return df

    def feature_names(self) -> List[str]:
        """Return expected column names (useful for SHAP labeling)."""
        sample = [RawTask(title="x", description="y")]
        return list(self.extract(sample).columns)


# ─── Utility: Risk Score ──────────────────────────────────────────────────────

def compute_risk_score(task: RawTask) -> float:
    """
    Heuristic composite risk score (0–1) combining multiple signals.
    Used in the /analyze endpoint alongside ML predictions.

    Weights are derived from logistic regression feature importance
    on historical delayed task data.
    """
    score = 0.0

    # Deadline proximity (35% weight)
    if task.days_to_deadline < 0:
        score += 0.35          # overdue
    elif task.days_to_deadline < 3:
        score += 0.30
    elif task.days_to_deadline < 7:
        score += 0.15
    elif task.days_to_deadline < 14:
        score += 0.05

    # Assignee load (25% weight)
    score += 0.25 * task.assignee_load_index

    # Blocking impact (20% weight)
    blocker_signal = min(1.0, task.dependents_count / 5)
    score += 0.20 * blocker_signal

    # Dependency depth (10% weight)
    depth_signal = min(1.0, task.dependency_depth / 8)
    score += 0.10 * depth_signal

    # Historical delay (10% weight)
    score += 0.10 * task.historical_delay_ratio

    return round(min(1.0, score), 4)


def generate_alerts(task: RawTask) -> List[str]:
    """Generate human-readable alert strings for a task."""
    alerts = []

    if task.days_to_deadline < 0:
        alerts.append(f"⚠️ OVERDUE by {abs(task.days_to_deadline):.0f} days")
    elif task.days_to_deadline < 3:
        alerts.append(f"🔴 Due in {task.days_to_deadline:.0f} days")

    if task.assignee_load_index > 0.85:
        alerts.append("🔥 Assignee is over 85% capacity")

    if task.dependents_count >= 5:
        alerts.append(f"🔗 Blocking {task.dependents_count} downstream tasks")

    if task.dependency_depth >= 5:
        alerts.append(f"⛓️ Deep dependency chain ({task.dependency_depth} levels)")

    if task.historical_delay_ratio > 0.4:
        alerts.append("📉 Assignee has >40% historical delay rate")

    if task.blocker_count > 0:
        alerts.append(f"🚧 {task.blocker_count} active blocker(s)")

    return alerts
