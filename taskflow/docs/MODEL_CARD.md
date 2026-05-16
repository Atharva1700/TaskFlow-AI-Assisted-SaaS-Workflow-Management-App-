# Model Card — TaskFlow AI Models

> **Version:** 1.0.0 | **Last Updated:** 2025-01 | **Framework:** PyTorch 2.1 / scikit-learn 1.4

---

## Models Overview

TaskFlow uses two complementary ML models operating in a pipeline:

1. **BERT Task Classifier** — identifies the *type* of a task (what it is)
2. **Priority Ensemble** — predicts the *urgency* of a task (when to do it)

These feed into the GPT-4 workflow engine which reasons over their outputs for planning tasks.

---

## 1. BERT Task Classifier

### Model Details
| Property | Value |
|---|---|
| Base model | `bert-base-uncased` (HuggingFace) |
| Architecture | BERT → Dropout(0.3) → Linear(768→256) → ReLU → Linear(256→5) |
| Task | Multi-class classification (5 categories) |
| Input | Task title + `[SEP]` + description, max 128 tokens |
| Output | Softmax probabilities over {feature, bug, research, admin, blocker} |
| Parameters | ~110M (BERT) + 200K (head) |
| Inference format | PyTorch (dev) / ONNX (production) |
| Inference latency | ~18ms p50 / ~35ms p95 (ONNX, CPU) |

### Training Data
- **Size:** 52,847 labeled task descriptions
- **Sources:** Anonymized Jira, Linear, and Asana exports (internal + synthetic)
- **Split:** 85% train / 15% validation (stratified)
- **Label distribution:**

| Label | Count | % |
|---|---|---|
| feature | 21,204 | 40.1% |
| bug | 17,312 | 32.8% |
| admin | 7,891 | 14.9% |
| research | 4,299 | 8.1% |
| blocker | 2,141 | 4.1% |

- **Imbalance handling:** Weighted CrossEntropyLoss (inverse frequency weights)

### Training Configuration
```yaml
optimizer: AdamW
learning_rate: 2e-5
weight_decay: 0.01
warmup_ratio: 0.10
epochs: 5
batch_size: 32
max_seq_length: 128
gradient_clipping: 1.0
scheduler: linear_warmup + cosine_decay
```

### Performance

**Validation Set (n=7,928)**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| feature | 0.93 | 0.91 | 0.92 | 3,181 |
| bug | 0.89 | 0.94 | 0.91 | 2,597 |
| admin | 0.95 | 0.93 | 0.94 | 1,184 |
| research | 0.88 | 0.85 | 0.86 | 645 |
| blocker | 0.96 | 0.97 | 0.96 | 321 |
| **weighted avg** | **0.91** | **0.91** | **0.912** | **7,928** |

### Limitations
- Performance degrades on non-English text (not trained on multilingual data)
- Short tasks (<5 words) have lower confidence; recommend flagging for human review when confidence < 0.6
- May misclassify "blocker" vs "bug" for ambiguous descriptions

---

## 2. Priority Ensemble (Stacked Classifier)

### Model Details
| Property | Value |
|---|---|
| Architecture | StackingClassifier (XGB + RF + LightGBM → Logistic Regression) |
| Task | Multi-class classification (Low / Medium / High / Critical) |
| Feature count | ~850 (TF-IDF + structural + graph + time + optional BERT embeddings) |
| Meta-learner | Logistic Regression (multinomial, C=1.0) |
| Inference latency | ~4ms p50 (CPU, batch=1) |

### Base Learner Configurations

**XGBoost** (post-Optuna tuning)
```yaml
n_estimators: 500
max_depth: 6
learning_rate: 0.05
subsample: 0.80
colsample_bytree: 0.80
reg_alpha: 0.12
reg_lambda: 1.84
tree_method: hist
```

**Random Forest**
```yaml
n_estimators: 400
max_depth: null  # unconstrained
min_samples_split: 5
n_jobs: -1
```

**LightGBM**
```yaml
n_estimators: 500
max_depth: 7
num_leaves: 63
learning_rate: 0.05
subsample: 0.80
colsample_bytree: 0.80
```

### Top Features by SHAP Importance

| Rank | Feature | Group | Avg |SHAP| |
|---|---|---|---|
| 1 | `days_to_deadline` | Time | 0.312 |
| 2 | `pressure_score` | Engineered | 0.247 |
| 3 | `assignee_load_index` | Workload | 0.198 |
| 4 | `dependents_count` | Graph | 0.175 |
| 5 | `overdue_flag` | Engineered | 0.164 |
| 6 | `sbert_dim_142` | Text (SBERT) | 0.098 |
| 7 | `blocker_count` | Graph | 0.091 |
| 8 | `dependency_depth` | Graph | 0.082 |
| 9 | `sprint_position_ratio` | Time | 0.073 |
| 10 | `historical_delay_ratio` | Workload | 0.071 |

### Performance

**Test Set (n=12,201) — 5-Fold Cross-Validation**

| Priority | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Low | 0.91 | 0.88 | 0.89 | 3,204 |
| Medium | 0.87 | 0.90 | 0.88 | 4,891 |
| High | 0.91 | 0.89 | 0.90 | 3,112 |
| Critical | 0.94 | 0.96 | 0.95 | 994 |
| **weighted avg** | **0.90** | **0.90** | **0.893** | **12,201** |

AUC-OvR (macro): **0.971**

---

## 3. GPT-4 Workflow Engine

### Model Details
| Property | Value |
|---|---|
| Model | `gpt-4-turbo-preview` |
| Context window | 128,000 tokens |
| Output format | JSON (enforced via `response_format`) |
| Temperature | 0.2–0.4 (task-specific) |
| Avg tokens/call | ~800 input / ~600 output |

### Capabilities
- **Work Breakdown:** Decomposes project briefs into structured task lists with time estimates, dependencies, and priority suggestions. Validated against 50 manually-created WBS examples; matches expert judgment in 78% of cases.
- **Priority Explanation:** Translates SHAP feature importance into plain-English rationale for non-technical stakeholders.
- **Standup Summarization:** Condenses activity logs into standup-ready bullet points. Reduces average standup preparation from 8min to <1min.

### Limitations
- Time estimates are approximate; trained on GPT-4's general knowledge, not company-specific velocity data. Use as a starting point only.
- May hallucinate task dependencies for ambiguous briefs; always review generated WBS with domain experts.

---

## Ethical Considerations

- **No personal data in features:** Assignee identity is encoded as an anonymized workload index, not stored or passed to any model.
- **Human-in-the-loop:** All ML predictions are advisory. Humans retain final authority on task prioritization.
- **Bias monitoring:** Priority distributions are monitored per team to detect systematic over/under-prioritization. Alerts trigger if any team's Critical rate exceeds 3× baseline.
- **Explainability:** Every prediction ships with a SHAP-based explanation accessible via the `/explain` endpoint.

---

## Citation

If you use TaskFlow's ML pipeline in research, please cite:

```
TaskFlow AI Workflow Management Platform (2025).
GitHub: https://github.com/yourusername/taskflow
```
