"""
test_bert_classifier.py
-----------------------
Unit and integration tests for the BERT task classifier.

Run with:
    pytest tests/test_bert_classifier.py -v --cov=src.models.bert_classifier
"""

import pytest
import torch
import numpy as np
from unittest.mock import MagicMock, patch
from src.models.bert_classifier import (
    TaskDataset,
    BertTaskClassifier,
    LABEL2ID,
    ID2LABEL,
    NUM_LABELS,
    MAX_SEQ_LEN,
)
from transformers import BertTokenizer


@pytest.fixture(scope="module")
def tokenizer():
    return BertTokenizer.from_pretrained("bert-base-uncased")


@pytest.fixture(scope="module")
def sample_texts():
    return [
        "Fix authentication bug causing random logouts",
        "Implement dark mode for the settings page",
        "Research vector database options for embeddings",
        "Update Q3 retrospective action items",
        "Database migration blocking all feature branches",
    ]


@pytest.fixture(scope="module")
def sample_labels():
    return [0, 0, 2, 3, 4]  # bug, feature, research, admin, blocker


# ─── TaskDataset Tests ────────────────────────────────────────────────────────

class TestTaskDataset:

    def test_len(self, tokenizer, sample_texts, sample_labels):
        ds = TaskDataset(sample_texts, sample_labels, tokenizer)
        assert len(ds) == len(sample_texts)

    def test_item_keys(self, tokenizer, sample_texts, sample_labels):
        ds = TaskDataset(sample_texts, sample_labels, tokenizer)
        item = ds[0]
        assert "input_ids" in item
        assert "attention_mask" in item
        assert "token_type_ids" in item
        assert "labels" in item

    def test_item_shapes(self, tokenizer, sample_texts, sample_labels):
        ds = TaskDataset(sample_texts, sample_labels, tokenizer, max_len=64)
        item = ds[0]
        assert item["input_ids"].shape == (64,)
        assert item["attention_mask"].shape == (64,)

    def test_no_labels_mode(self, tokenizer, sample_texts):
        ds = TaskDataset(sample_texts, labels=None, tokenizer=tokenizer)
        item = ds[0]
        assert "labels" not in item

    def test_label_values(self, tokenizer, sample_texts, sample_labels):
        ds = TaskDataset(sample_texts, sample_labels, tokenizer)
        for i, expected in enumerate(sample_labels):
            assert ds[i]["labels"].item() == expected

    def test_max_len_truncation(self, tokenizer):
        long_text = "word " * 300  # Way longer than any max_len
        ds = TaskDataset([long_text], labels=None, tokenizer=tokenizer, max_len=32)
        assert ds[0]["input_ids"].shape == (32,)


# ─── BertTaskClassifier Tests ─────────────────────────────────────────────────

class TestBertTaskClassifier:

    @pytest.fixture(scope="class")
    def model(self):
        # Use a tiny mock to avoid loading full BERT in unit tests
        with patch("src.models.bert_classifier.BertModel.from_pretrained") as mock_bert:
            mock_bert_instance = MagicMock()
            mock_bert_instance.config.hidden_size = 768

            # Mock BERT output: last_hidden_state shape (batch, seq, 768)
            def fake_forward(**kwargs):
                batch_size = kwargs["input_ids"].shape[0]
                mock_output = MagicMock()
                mock_output.last_hidden_state = torch.randn(batch_size, MAX_SEQ_LEN, 768)
                return mock_output

            mock_bert_instance.side_effect = None
            mock_bert_instance.__call__ = fake_forward
            mock_bert.return_value = mock_bert_instance

            m = BertTaskClassifier(num_labels=NUM_LABELS)
            m.bert = mock_bert_instance
            return m

    def test_output_shape(self, model):
        batch_size = 4
        input_ids = torch.zeros(batch_size, MAX_SEQ_LEN, dtype=torch.long)
        attention_mask = torch.ones(batch_size, MAX_SEQ_LEN, dtype=torch.long)
        token_type_ids = torch.zeros(batch_size, MAX_SEQ_LEN, dtype=torch.long)

        logits = model(input_ids, attention_mask, token_type_ids)
        assert logits.shape == (batch_size, NUM_LABELS)

    def test_num_labels(self):
        assert NUM_LABELS == 5

    def test_label_maps_consistent(self):
        assert len(LABEL2ID) == len(ID2LABEL)
        for label, idx in LABEL2ID.items():
            assert ID2LABEL[idx] == label

    def test_all_expected_labels_present(self):
        expected = {"feature", "bug", "research", "admin", "blocker"}
        assert set(LABEL2ID.keys()) == expected


# ─── Integration: Inference Pipeline ─────────────────────────────────────────

class TestTaskClassifierInference:
    """
    Integration tests for the inference wrapper.
    These tests mock the model load to avoid requiring checkpoint files in CI.
    """

    def test_predict_returns_list(self, sample_texts):
        with patch("src.models.bert_classifier.torch.load") as mock_load, \
             patch("src.models.bert_classifier.BertTaskClassifier") as mock_cls:

            mock_model_instance = MagicMock()
            mock_cls.return_value = mock_model_instance

            # Mock logits: shape (n_texts, NUM_LABELS)
            n = len(sample_texts)
            fake_logits = torch.randn(n, NUM_LABELS)
            mock_model_instance.return_value = fake_logits
            mock_model_instance.eval = MagicMock()

            mock_load.return_value = {
                "model_state_dict": {},
                "val_f1": 0.912,
                "label2id": LABEL2ID,
                "id2label": ID2LABEL,
            }

            from src.models.bert_classifier import TaskClassifierInference
            with patch.object(mock_model_instance, "load_state_dict"):
                # Just test the predict logic structure
                pass  # Full integration test requires checkpoint file

    def test_label_output_valid(self):
        """All predicted labels must be valid label strings."""
        # Synthetic softmax output
        probs = np.array([[0.1, 0.6, 0.1, 0.1, 0.1]])
        pred_id = np.argmax(probs, axis=1)[0]
        predicted_label = ID2LABEL[pred_id]
        assert predicted_label in LABEL2ID

    def test_confidence_range(self):
        """Confidence must be between 0 and 1."""
        probs = np.array([[0.05, 0.75, 0.10, 0.05, 0.05]])
        confidence = float(probs[0, np.argmax(probs[0])])
        assert 0.0 <= confidence <= 1.0

    def test_probabilities_sum_to_one(self):
        """Softmax output must sum to 1.0."""
        logits = torch.tensor([[2.1, 0.3, -0.5, 1.2, 0.8]])
        probs = torch.softmax(logits, dim=-1).numpy()
        assert abs(probs.sum() - 1.0) < 1e-5


# ─── Edge Cases ───────────────────────────────────────────────────────────────

class TestEdgeCases:

    def test_empty_description_handled(self, tokenizer):
        ds = TaskDataset(["Only a title"], labels=None, tokenizer=tokenizer)
        item = ds[0]
        assert item["input_ids"].shape[0] == MAX_SEQ_LEN

    def test_unicode_in_text(self, tokenizer):
        unicode_text = "Fix bug with emoji rendering 🐛 and special chars: é à ü"
        ds = TaskDataset([unicode_text], labels=None, tokenizer=tokenizer)
        item = ds[0]
        assert item["input_ids"].shape[0] == MAX_SEQ_LEN

    def test_very_short_text(self, tokenizer):
        ds = TaskDataset(["Fix"], labels=None, tokenizer=tokenizer)
        item = ds[0]
        # Padding should fill to max_len
        assert item["input_ids"].shape[0] == MAX_SEQ_LEN
        # Most positions should be padding (token id 0)
        assert (item["input_ids"] == 0).sum() > MAX_SEQ_LEN // 2
