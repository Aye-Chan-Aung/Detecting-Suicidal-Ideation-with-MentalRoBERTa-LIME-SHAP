# Detecting Suicidal Ideation with MentalRoBERTa + LIME & SHAP

Explainable detection of suicidal ideation in social-media posts, using a **domain-specific transformer (MentalRoBERTa)** paired with two explainable-AI methods — **LIME** and **SHAP** — and a negation-preserving stop-word filtering study.

> ⚠️ **Content & ethics note.** This project analyses real Reddit posts that express suicidal ideation, for research purposes only. It is a **triage/research aid, not a clinical or diagnostic tool**, and must not be used to make decisions about real individuals. If you or someone you know is struggling, please contact a local crisis line or emergency services.

---

## Overview

Signs of suicidal ideation often appear on social media before a person reaches professional help, and the volume of posts is far beyond what human moderators can review. Automated detection can help — but in a mental-health setting, a flagged post can only be trusted if its reasoning is **transparent**.

This project therefore has two goals at once:

1. **Detection** — fine-tune MentalRoBERTa to classify Reddit posts as *suicide* vs. *non-suicide*, and benchmark it against three general models.
2. **Explanation** — apply LIME and SHAP to reveal *which words* drove each prediction, and study how **stop-word removal (while keeping negations)** affects explanation quality.

**Research question:** *Does domain-specific pre-training (MentalRoBERTa) improve both accuracy AND explanation quality compared to general models (DistilBERT, BERT, RoBERTa)?*

This notebook is **model 4 of 4** in a comparison study (MentalRoBERTa); the other three models follow the same pipeline.

---

## Key features

- **Domain-specific model** — [`mental/mental-roberta-base`](https://huggingface.co/mental/mental-roberta-base), pre-trained on mental-health Reddit text (r/depression, r/SuicideWatch, r/Anxiety).
- **Dual explainability** — LIME and SHAP applied to the same posts, so their agreement can be used as a validation signal.
- **Negation-preserving stop-word filtering** — removes uninformative filler words but deliberately keeps negations (*not, never, no…*), which flip meaning in crisis language.
- **Before/after comparison** — every post is explained **with and without** stop-word removal, showing how filtering sharpens the explanations.
- **Fair benchmarking** — identical preprocessing, splits, and hyper-parameters across all four models.

---

## Results

On the held-out test set, MentalRoBERTa achieved strong and **balanced** performance across both classes:

| Metric | Score |
|---|---|
| Accuracy | ~0.99 |
| Precision | ~0.99 |
| Recall | ~0.99 |
| F1-score | ~0.99 |

> Replace these with your exact numbers from **Cell 13 / Cell 30** of the notebook.

**Explainability finding:** before filtering, the top words in each explanation are dominated by meaningless filler (*i, if, it…*). After removing stop words while keeping negations, meaningful emotional words rise to the top (*worthless, lost, suicidal…*), so the model's reasoning becomes readable and trustworthy. Where LIME and SHAP independently highlight the same words, confidence in the explanation increases.

> **Note on a single-dataset caveat:** very high accuracy is partly expected on one clean dataset. Cross-dataset validation is listed under future work.

---

## Dataset

- **Source:** [Suicide and Depression Detection dataset (Kaggle)](https://www.kaggle.com/datasets/nikhileswarkomati/suicide-watch) — `Suicide_Detection.csv`
- **Content:** Reddit posts labelled `suicide` / `non-suicide`
- **Preprocessing:** remove URLs & HTML, expand contractions, trim repeated characters, drop duplicates/nulls, cap very long posts at the 99th percentile, lowercase
- **Split:** 80 / 20 stratified train–test

The dataset is **not included** in this repository. Download it from Kaggle and update the path in the "Load Dataset" cell:

```python
df = pd.read_csv("path/to/Suicide_Detection.csv")
```

---

## Model & training setup

| Setting | Value |
|---|---|
| Base model | `mental/mental-roberta-base` (+ classification head) |
| Max sequence length | 128 |
| Epochs | 3 |
| Learning rate | 2e-5 |
| Batch size | 16 (train) / 32 (eval) |
| Warm-up steps | 500 |
| Weight decay | 0.01 |
| Best-model metric | F1-score |
| Mixed precision | fp16 (when a GPU is available) |

A **GPU is strongly recommended** — full training takes roughly 45–90 minutes on a single GPU.

---

## Repository structure

```
.
├── mentalroberta.ipynb      # Main notebook (this project)
├── README.md                # This file
└── requirements.txt         # Python dependencies (optional, see below)
```

---

## Getting started

### 1. Requirements

```bash
pip install transformers accelerate shap lime contractions nltk \
            scikit-learn pandas numpy matplotlib seaborn torch
```

The notebook also downloads NLTK stop words on first run:

```python
import nltk
nltk.download('stopwords')
```

### 2. Run

1. Download `Suicide_Detection.csv` from Kaggle (link above).
2. Open `mentalroberta.ipynb` (Kaggle, Google Colab, or Jupyter with a GPU).
3. Update the dataset path in the "Load Dataset" cell.
4. Run the cells in order.

> The notebook was developed on **Kaggle** (paths like `/kaggle/input/...` and `/kaggle/working/...`). On Colab or a local machine, adjust these paths.

---

## How the notebook is organised

1. **Setup & data** — install packages, load and clean the dataset, train/test split, tokenisation.
2. **Model** — fine-tune MentalRoBERTa, evaluate (accuracy, precision, recall, F1), confusion matrix.
3. **Part 1 — XAI without stop-word removal** — LIME & SHAP on a suicide post and a non-suicide post.
4. **Part 2 — XAI with stop-word removal** — the same explanations after negation-preserving filtering.
5. **Part 3 — LIME vs SHAP comparison** — top-word overlap (agreement) for both posts, plus a final summary.

---

## Explainability methods

- **LIME** (Local Interpretable Model-agnostic Explanations) — perturbs a post many times and observes how the prediction shifts, to score each word's influence.
- **SHAP** (SHapley Additive exPlanations) — uses game theory (Shapley values) to fairly distribute the prediction across the words.

Because the two methods work on different principles, agreement between them is treated as evidence that the model is reasoning on genuine cues rather than noise.

> **Colour convention in the charts:** by default LIME colours a word by whether it pushes toward the predicted class. In this project the charts are set so that **red = toward Suicide** and **green = toward Non-Suicide**; a legend is drawn on each chart to avoid ambiguity.

---

## Limitations & future work

- **Single, English-only Reddit dataset** — may not generalise to other platforms or languages. *Next step: cross-dataset validation.*
- **Binary labels** miss the severity and nuance of risk.
- **LIME/SHAP are local** — they explain individual posts, not the whole model.
- **Detection ≠ diagnosis** — the model signals correlation, not clinical judgement.
- Possible extensions: add a gradient-based XAI method (e.g. Integrated Gradients), handle longer posts, and bring in expert review of the explanations.

---

## References

- Ji, S., Zhang, T., Ansari, L., Fu, J., Tiwari, P., & Cambria, E. (2022). *MentalBERT: Publicly Available Pretrained Language Models for Mental Healthcare.* LREC 2022.
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL.
- Liu, Y., et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* arXiv:1907.11692.
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier (LIME).* KDD.
- Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions (SHAP).* NeurIPS.

---

## Acknowledgements

This project was carried out during a research internship at **Yuan Ze University (YZU), Taiwan**, under the supervision of **Professor Priyanka Chand Bhatt**, in collaboration with **King Mongkut's University of Technology Thonburi (KMUTT)**.

## Author

**Aye Chan Aung** — [GitHub profile](https://github.com/your-username)

*Please update the GitHub link above with your username.*
