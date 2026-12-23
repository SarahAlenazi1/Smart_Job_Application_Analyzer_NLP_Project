# DECISIONS.md — Smart Job Application Analyzer

This file explains each design and model choice and the evidence behind it. The evidence comes from the submitted notebook run on Google Colab.
Validation numbers were used to make the choices. Test numbers were computed after the choices were frozen.

---

## 1. Data

| Decision | Why | Evidence |
|---|---|---|
| Use **Arabic CV Scoring** (7,220 CVs, 24 categories) as the main dataset | Public, Arabic, labelled, and close to the task | Classes are balanced: 223–328 CVs per class |
| Second target = **suitability level** from `suitability_score` (Low ≤ 59, Medium 60–74, High ≥ 75) | The project classifies two targets. The score is real dataset data, and fixed bins avoid using test statistics | Balanced classes: High 2,821 · Medium 2,278 · Low 2,121 |
| **Group-aware split** by `original_cv` (70 / 15 / 15) | Several rows share the same source resume; splitting by group prevents leakage | 7,220 rows → 7,218 source groups; the code asserts no group is shared between train and test |
| Remove exact duplicate texts (`keep=False`) | Prevents leakage between splits | — |
| **Frozen test set** with a printed hash | Requirement: the test set stays untouched until the final report | Test = 1,083 CVs, sha256 `1be701f50c69…` |

## 2. Preprocessing

| Decision | Why | Evidence |
|---|---|---|
| A single versioned `preprocess()` (`resume-preproc-v1.1`) used in training, indexing, search, QA and inference | Requirement: one versioned preprocessing module everywhere | The version is saved in the index manifest and in `manifest.json` |
| Regexes for email, URL, Saudi mobile (incl. `00966`), international and `(555) 123-4567` phones, and national IDs (also with spaces) | CVs use many phone and ID formats, and the requirement is 100% recall | **PII recall 30/30 = 100%**; no false positives on years, salaries or GPA |
| Do not remove punctuation, stop words or diacritics | Transformers use them | — |

## 3. Models

| Component | Choice | Why | Evidence |
|---|---|---|---|
| Baseline | TF-IDF + LinearSVC (default settings) | Required baseline | Val macro-F1: category 0.845, suitability 0.839 |
| Classifier | `xlm-roberta-base`, 4 epochs, lr 3e-5, batch 16 | Multilingual: it understands English CVs without English training data | Val macro-F1: category **0.859**, suitability **0.820**. On English CVs (test): XLM-R **0.551** vs TF-IDF 0.205 |
| `MAX_LENGTH = 256` (instead of 128) | CVs are long, and 128 tokens cut most of the content | Long CVs still score lowest (test F1 0.599 vs 0.971 for short CVs) |
| Long CVs: first 256 tokens vs **averaging logits over 256-token chunks** (stride 64), chosen per task | Truncation loses the end of long CVs | Val macro-F1 — category: first 256 **0.859** vs chunks 0.841 → first 256; suitability: 0.820 vs chunks **0.824** → chunks |
| NER | `xlm-roberta-base` **fine-tuned on WikiANN-ar** (3 epochs, lr 3e-5), compared with pretrained `Davlan/xlm-roberta-base-ner-hrl` | Keep whichever scores higher on validation | Val entity-F1: fine-tuned **0.844** vs pretrained 0.299 → fine-tuned. Test: P 0.851, R 0.823, **F1 0.837**. Trade-off: the pretrained model splits the CV example correctly (أحمد سالم / أرامكو / الظهران / جامعة الملك سعود / الرياض); the fine-tuned one learned WikiANN's long spans and merges "أرامكو بالظهران" and "جامعة الملك سعود في الرياض" into single ORG entities |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` | Multilingual and fast | recall@10 = 0.860 |
| Re-ranker | `mmarco-mMiniLMv2-L12-H384-v1`, used only if it wins on validation | Multilingual cross-encoder | Val (200 queries): FAISS only recall 0.86 / MRR **0.687** vs re-rank 0.88 / 0.589 → **FAISS only**. Test: 0.860 / **0.719** vs 0.860 / 0.580 |
| Resume ↔ job match | Same embedder (cosine) + cross-encoder; no new model | Reuses the search models; no extra model to download | Job → CV recall@10 0.913, MRR@10 0.777 (FAISS only); Spearman vs `ai_match_score`: cosine 0.543, cross-encoder −0.005 → report cosine as the main match score |
| QA | `deepset/xlm-roberta-base-squad2` | Trained on SQuAD 2.0, so it can say "no answer" | 17/20, with all 14 answerable questions correct |

## 4. Final results (frozen test set)

| Task | Model | Accuracy | Macro-P | Macro-R | Macro-F1 |
|---|---|---|---|---|---|
| Job category | TF-IDF + SVM | 0.825 | 0.834 | 0.826 | 0.826 |
| Job category | XLM-R | **0.857** | **0.862** | **0.858** | **0.857** |
| Suitability | TF-IDF + SVM | 0.864 | **0.876** | 0.864 | 0.868 |
| Suitability | XLM-R | 0.864 | 0.872 | **0.870** | **0.871** |

## 5. Requirements

Met (8/10): PII recall 100%, NER entity-F1 0.837, QA honest nulls 17/20, search recall@10 0.860, search MRR@10 0.719 (FAISS only), invariance 0.999, MFT 0.958, 154 errors exported (156 read by hand).

Not met, and why:

| Requirement | Result | Explanation |
|---|---|---|
| Classifier beats TF-IDF by ≥ 8 pts | **+3.14** | The Arabic CVs contain the job title and many domain keywords, which makes TF-IDF very strong (0.826). The remaining errors are mostly label noise and generic CVs (§6), which no model can fix. On English CVs the gain is +35 pts (0.551 vs 0.205). |
| Clitic tests all green | **2/5** (pretrained model: 3/5) | The fine-tuned model passes `جدة / وجدة` and `بمكة`, but finds nothing in `بالرياض` (twice) and `للدمام`: WikiANN tags whole Wikipedia titles, so the model rarely sees a location glued to a preposition. Choosing NER by WikiANN validation F1 improved the benchmark but not this resume-style test. |

## 6. Error analysis — 156 validation errors read by hand

All 156 XLM-R validation errors from the development run were read (the final Colab run exported 154; the error types are expected to be similar because the model, data and split are the same, and the most common confusions — ADVOCATE→HEALTHCARE, BANKING→FINANCE, SALES→APPAREL — are the same). Each one is labelled in `val_errors_reviewed.csv` (columns `error_category`, `note`).

| Error type | Count | Share | Description |
|---|---|---|---|
| Label noise | 71 | 46% | The CV content does not match its label. Examples: a nurse or pharmacist CV labelled ADVOCATE, an attorney labelled APPAREL, a pharmacist labelled INFORMATION-TECHNOLOGY. The prediction is often more plausible than the label. |
| Generic / templated CV | 53 | 34% | Placeholders (`[اسم المرشح]`), a "skills" template shared across categories, synthetic "ضعيف جداً ومبتدئ بدون خبرة" CVs. Low-information CVs fall into a few sink classes (AVIATION is predicted 19 times). |
| Overlapping classes | 22 | 14% | FINANCE / ACCOUNTANT / BANKING, SALES / APPAREL, DESIGNER / ARTS / DIGITAL-MEDIA, ENGINEERING / CONSTRUCTION / IT |
| Translation artifacts | 8 | 5% | Chinese, Cyrillic or Spanish fragments; a mistranslated title (interior *designer* → "المهندسة الداخلية") |
| Clear model mistake | 2 | 1% | The content clearly matches the label (e.g. an HR coordinator predicted as ADVOCATE) |

### Top-3 fixes

1. **Clean the labels and handle overlapping classes.** This covers 60% of the errors.
   Use confidence-based label review (for example cleanlab: flag training CVs where the model strongly disagrees with the label),
   relabel or drop them, and report a hierarchical metric that groups FINANCE / ACCOUNTANT / BANKING and SALES / APPAREL.
2. **Detect generic and templated CVs.** This covers 34% of the errors.
   Find near-duplicate templates with the existing embeddings (cosine similarity > 0.95 across different labels) and remove them
   from training. At inference, return `"uncertain"` when the top-class probability is low instead of forcing a sink class.
3. **Handle long CVs and translation noise.**
   Long CVs score F1 0.599 vs 0.971 for short ones. Averaging 256-token chunks was tried (it helps suitability but not
   job category, §3); next try head + tail truncation or a long-context model. Strip non-Arabic/Latin scripts (Chinese, Cyrillic) in `preprocess()` as a new version.
