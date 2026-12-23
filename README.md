# 📄 Smart Job Application Analyzer

**Final Project — Natural Language Processing with Transformers (SDAIA Academy)**

## 1. Project Overview

A bilingual (Arabic / English) NLP pipeline that turns an unstructured resume into a structured result. It masks personal
information, classifies the resume, extracts named entities, retrieves similar resumes with **semantic search (FAISS)**, scores
how well a resume matches a **job description**, and answers questions about a resume.

```text
Resume → PII Masking → Category & Suitability → Entities → Similar Resumes → Job Match → JSON Response
```

Main file: [`Smart_Job_Application_Analyzer_NLP_Project.ipynb`](Smart_Job_Application_Analyzer_NLP_Project.ipynb)

## 2. Problem Description

**What problem are we solving?** Recruitment teams often receive large numbers of resumes in different formats and languages.
Manually reviewing them and comparing them with job requirements can be time-consuming.

**What does the pipeline do?**

- Classifies resumes by professional category (24 classes) and suitability level (Low / Medium / High).
- Extracts named entities and relevant information (people, organizations, locations).
- Identifies and masks personally identifiable information (PII).
- Analyzes resume ↔ job description similarity.
- Retrieves similar resumes using semantic search.
- Answers questions based on resume content, and says "no answer" when the resume does not contain it.

**What is the expected output?** One JSON response per resume:

```json
{
  "masked_text": "محلل بيانات لديه خبرة 3 سنوات ... البريد: [EMAIL] جوال [PHONE]",
  "job_category": "INFORMATION-TECHNOLOGY",
  "suitability_level": "High",
  "entities": [{"type": "LOC", "start": 61, "end": 67}],
  "similar_cases": [{"doc_id": "B005191", "score": 0.719}],
  "job_match": {"cosine_similarity": 0.748, "rerank_score": 5.893}
}
```

## 3. Dataset & Model Used

### Datasets

| Dataset | Size | Use |
|---|---|---|
| [Arabic CV Scoring](https://huggingface.co/datasets/omaraboelmaaty/arabic-cv-scoring-dataset) | 7,220 Arabic resumes, 24 categories | classification, search index |
| [Resume-Job Fit](https://huggingface.co/datasets/batuhanmtl/job_resume_fit) | 2,385 resume/job pairs, 23 job descriptions | resume ↔ job similarity evaluation |
| [WikiANN (Arabic)](https://huggingface.co/datasets/unimelb-nlp/wikiann) | train / validation / test splits | NER fine-tuning and evaluation |

| Column (Arabic CV Scoring) | Use |
|---|---|
| `arabic_cv` | input text |
| `category` | target 1: job category (24 classes, 223–328 resumes each) |
| `suitability_score` (42–88) | target 2: `suitability_level`, with Low ≤ 59 · Medium 60–74 · High ≥ 75 |
| `original_cv` | source group, so the same resume never appears in both train and test |

**Split:** 70 / 15 / 15, group-aware and stratified. Train 5,054 · Validation 1,083 · Test 1,083. The test set is frozen (hashed)
and used only in the final evaluation.

### Models

| Component | Model | Why |
|---|---|---|
| Baseline | TF-IDF + LinearSVC | classic baseline; fast and strong on keyword-rich text |
| Classifiers | `xlm-roberta-base` (fine-tuned) | multilingual: it handles Arabic and English resumes |
| NER | `xlm-roberta-base` fine-tuned on WikiANN-ar (chosen over the pretrained `Davlan/xlm-roberta-base-ner-hrl`) | Arabic PER / ORG / LOC; much higher validation entity-F1 (0.844 vs 0.299) |
| Embeddings | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | multilingual and light |
| Re-ranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | multilingual cross-encoder; tested, but FAISS only was chosen on validation |
| QA | `deepset/xlm-roberta-base-squad2` | trained on SQuAD 2.0, so it can return "no answer" |

## 4. Workflow / Architecture

```mermaid
flowchart TD
    A([Resume · Arabic / English]) --> B[preprocess<br/>mask EMAIL · PHONE · ID · URL]
    B --> C1[Job category<br/>XLM-R · first 256 tokens]
    B --> C2[Suitability level<br/>XLM-R · averaged chunks]
    B --> C3[NER fine-tuned on WikiANN-ar<br/>PER · ORG · LOC]
    B --> S1[FAISS top-10<br/>re-rank optional]
    S1 --> S2[Similar resumes]
    J([Job description · optional]) --> M[Resume ↔ job match<br/>cosine + cross-encoder]
    B --> M
    C1 & C2 & C3 & S2 & M --> OUT([JSON response])
    B --> QA[Extractive QA<br/>answer or None]
```

| Step | What happens |
|---|---|
| Preprocessing | one versioned `preprocess()` (`resume-preproc-v1.1`): NFC, Arabic digits → Latin, PII masking, removes tatweel and extra spaces |
| Baseline | TF-IDF + LinearSVC for both targets |
| Fine-tuning | `xlm-roberta-base`: 4 epochs, lr 3e-5, batch 16, max length 256. Long resumes: first 256 tokens vs averaging 256-token chunks, chosen per task on validation (category: first 256 · suitability: chunks) |
| NER | pretrained `Davlan/xlm-roberta-base-ner-hrl` vs `xlm-roberta-base` fine-tuned on WikiANN-ar (3 epochs); the better one on validation is kept |
| Semantic search | `paraphrase-multilingual-MiniLM-L12-v2` embeddings → versioned FAISS index; `mmarco-mMiniLMv2` re-rank is used only if it wins on validation (it did not) |
| Job match | the same embedder (cosine) and cross-encoder; no extra model |
| QA | `deepset/xlm-roberta-base-squad2` with `handle_impossible_answer=True` |
| Service | `analyze(resume, job_description=None)` returns the JSON response |

## 5. Results & Evaluation

These are the outputs of the submitted notebook, run on Google Colab (GPU), measured on the frozen test set.

**Classification**

| Task | Model | Accuracy | Precision | Recall | Macro-F1 |
|---|---|---|---|---|---|
| Job category | TF-IDF + SVM | 0.825 | 0.834 | 0.826 | 0.826 |
| Job category | **XLM-R** | **0.857** | **0.862** | **0.858** | **0.857** |
| Suitability | TF-IDF + SVM | 0.864 | 0.876 | 0.864 | 0.868 |
| Suitability | **XLM-R** | 0.864 | 0.872 | **0.870** | **0.871** |

**Slices** (job category, macro-F1; the XLM-R column shows the 95% bootstrap CI)

| Slice | n | TF-IDF + SVM | XLM-R |
|---|---|---|---|
| Short resumes (≤ 100 words) | 518 | 0.948 | **0.971** [0.955, 0.985] |
| Medium (100–300 words) | 235 | 0.835 | **0.902** [0.852, 0.935] |
| Long (> 300 words) | 330 | 0.577 | 0.599 [0.538, 0.643] |
| English resumes (never trained on) | 393 | 0.205 | **0.551** [0.500, 0.588] |

**Search and job match**

| Evaluation | FAISS only | FAISS + re-rank |
|---|---|---|
| Resume → similar resumes: recall@10 / MRR@10 | 0.860 / 0.719 | 0.860 / 0.580 |
| English job → Arabic resumes: recall@10 / MRR@10 | 0.913 / 0.777 | 0.913 / 0.506 |

The match scores were also compared with the dataset's own `ai_match_score` (Spearman correlation): cosine similarity 0.543,
cross-encoder −0.005.

**Requirements**

| Requirement | Result | Target | |
|---|---|---|---|
| PII masking recall | 100% (30/30) | 100% | ✅ |
| Classifier gain over TF-IDF | +3.14 pts | ≥ +8 | ❌ |
| NER entity-F1 (WikiANN-ar test, fine-tuned) | 0.837 | ≥ 0.80 | ✅ |
| NER clitic tests | 2/5 | all | ❌ |
| QA honest nulls | 17/20 | ≥ 17 | ✅ |
| Search recall@10 | 0.860 | ≥ 0.80 | ✅ |
| Search MRR@10 (FAISS only, chosen on validation) | 0.719 | ≥ 0.70 | ✅ |
| Behavioural invariance | 0.999 | ≥ 0.95 | ✅ |
| Behavioural MFT | 0.958 | ≥ 0.90 | ✅ |
| Errors exported / read by hand | 154 / 156 | ≥ 100 | ✅ |

**Key findings**

- 8 of 10 requirements are met. The two misses are the +8 pt classifier gain and the clitic tests.
- XLM-R beats TF-IDF on job category by +3.1 pts. Arabic resumes contain the job title and domain keywords, so TF-IDF is
  already strong. XLM-R's real advantage is cross-lingual: 0.551 vs 0.205 on English resumes.
- Three improvements were each chosen on the **validation** split:
  - **NER:** fine-tuning XLM-R on WikiANN-ar raised entity-F1 from 0.299 to 0.844 (validation) and 0.837 (test). The trade-off:
    it learned WikiANN's long spans, so on resume text it can merge words (e.g. "أرامكو بالظهران" as one ORG), and the clitic
    tests are 2/5 (pretrained model: 3/5).
  - **Search:** re-ranking raised recall@10 slightly (0.86 → 0.88) but lowered MRR@10 (0.687 → 0.589), so FAISS only was kept.
  - **Long resumes:** averaging 256-token chunks helped suitability (0.820 → 0.824) but not job category (0.859 → 0.841), so
    chunking is used for suitability only. Long resumes remain the weakest category slice (≈ 0.60).
- 154 validation errors were exported in this run. The 156 errors read by hand come from an earlier development run
  ([`val_errors_reviewed.csv`](val_errors_reviewed.csv)): 46% label noise, 34% generic or templated resumes, 14% overlapping
  classes, 5% translation artifacts, 1% clear model mistakes.

Model choices and the evidence for them: [`DECISIONS.md`](DECISIONS.md).

## 6. Technologies Used

| Purpose | Technology |
|---|---|
| Models | Hugging Face `transformers` 4.57.3, PyTorch |
| Data | Hugging Face `datasets`, pandas |
| Baseline & metrics | scikit-learn (TF-IDF, LinearSVC, metrics) |
| Embeddings & re-ranking | `sentence-transformers` (bi-encoder + cross-encoder) |
| Vector index | FAISS (`faiss-cpu`) |
| Visualization | matplotlib |
| Environment | Python 3, Google Colab (T4 GPU) |

## 7. How to Run the Project

### Google Colab (recommended)
1. Open [colab.research.google.com](https://colab.research.google.com) → **File → Upload notebook** → choose
   `Smart_Job_Application_Analyzer_NLP_Project.ipynb` (or **File → Open notebook → GitHub** and paste this repository URL).
2. **Runtime → Change runtime type → T4 GPU**.
3. Run the first cell (`%pip install ...`), then **Runtime → Restart session**.
4. Run the remaining cells from top to bottom. All datasets download from Hugging Face automatically, so no upload is needed.
5. Outputs (models, FAISS index + manifest, metric CSVs) are saved to `/content/job_analyzer/`.

To analyze a new resume after the notebook has run:

```python
analyze("...resume text...", job_description="...optional job description...")
```

### Local
Requires Python 3.10+. An NVIDIA GPU is recommended.

```bash
git clone https://github.com/<your-username>/<repository-name>.git
cd <repository-folder>
pip install "transformers==4.57.3" datasets accelerate sentence-transformers faiss-cpu scikit-learn matplotlib jupyter
jupyter notebook Smart_Job_Application_Analyzer_NLP_Project.ipynb
```

In the setup cell, change `OUT = Path("/content/job_analyzer")` to a local folder, then run all cells from top to bottom.

## 8. Limitations & Future Improvements

**Limitations**
- The Arabic resumes are machine translations of English resumes.
- Suitability levels come from fixed bins of a dataset score.
- NER is trained on Wikipedia (WikiANN) entities, does not extract skills or degrees, and struggles with attached clitics (2/5).
- Regex PII masking does not mask names.

**Future improvements**
- Clean noisy labels with confidence-based review, and group overlapping classes (FINANCE / ACCOUNTANT / BANKING).
- Better long-resume handling for job category (head + tail truncation, or a long-context model).
- Fine-tune NER on annotated resume text, with resume entities (skills, degrees, job titles) and clitic-aware spans.
- Detect templated resumes and return "uncertain" when confidence is low.
- Serve `analyze()` as an API (FastAPI) with a batch endpoint.

## 9. SDAIA Academy GitHub Repository Link

🔗 [https://github.com/SDAIAAcademy](https://github.com/SDAIAAcademy)
