# Hallucination Detection in RAG Pipelines Using Multi-Method Trust Scoring

> A Retrieval-Augmented Generation (RAG) question-answering system that tells you **how far each answer can be trusted**. Every sentence of an answer is checked by three independent detectors, and the scores are fused into a single, adjustable **trust score**.

**B.Tech (Computer Science & Engineering) final-year project, 2026–27**
Annasaheb Dange College of Engineering and Technology, Ashta (Shivaji University, Kolhapur)

| Team member | URN |
|---|---|
| Vaishnavi Shrikant Rajmane | 23031008 |
| Pranav Rajendra Chavan | 23031007 |
| Harshad Dhananjay Jamdar | 23031005 |
| Aditya Dhananjay Patil | 1022031006 |

**Project guide:** Ms. Ashwini A. Todkar

---

## Table of Contents

1. [Overview](#1-overview)
2. [Key Features](#2-key-features)
3. [How It Works](#3-how-it-works)
4. [Trust Score](#4-trust-score)
5. [Tech Stack](#5-tech-stack)
6. [Project Structure](#6-project-structure)
7. [Installation](#7-installation)
8. [Usage](#8-usage)
9. [Streamlit Application](#9-streamlit-application)
10. [Evaluation on RAGTruth](#10-evaluation-on-ragtruth)
11. [Knowledge Base](#11-knowledge-base)
12. [Testing](#12-testing)
13. [Limitations](#13-limitations)
14. [Future Work](#14-future-work)
15. [Troubleshooting](#15-troubleshooting)
16. [References](#16-references)
17. [Acknowledgements](#17-acknowledgements)

---

## 1. Overview

Large Language Models (LLMs) answer fluently, but they sometimes produce **hallucinations**: confident statements that are unsupported by, or contradict, the available evidence. RAG reduces this by grounding the model in passages retrieved from a document collection, but it does not eliminate it. The retriever can return the wrong passage, the model can misread the right one, or it can add details that appear nowhere in the context. Most RAG applications give the user no signal about which answers deserve trust.

This project builds a complete RAG pipeline from open-source components and adds a **Multi-Method Trust-Scoring Framework** on top of it:

- The answer is split into sentences.
- Each sentence is scored by **three complementary detectors**: embedding similarity, LLM-as-a-Judge and self-consistency.
- The three scores are combined into a weighted **trust score** between 0 and 1.
- The answer is flagged as a likely hallucination when its **weakest sentence** falls below a configurable threshold.

The framework is **black-box**: it needs only the question, the retrieved context and the generated text, so it works unchanged with a local open model (Llama 3) and a cloud model (Gemini).

## 2. Key Features

- **Complete RAG pipeline:** document loading, chunking (400 characters, 50 overlap), MiniLM embeddings, persistent ChromaDB store, top-k retrieval, grounded prompting.
- **Two answer generators on the same context:** Llama 3 (local, through Ollama) and Gemini (cloud, `gemini-3.5-flash-lite`), so the two models can be compared fairly.
- **Three sentence-level detectors:** embedding similarity, LLM-as-a-Judge, self-consistency.
- **Transparent trust score:** per-sentence scores and the arithmetic behind them are visible in the app.
- **Honest-refusal handling:** an explicit "I don't know" is treated as fully trustworthy instead of being wrongly flagged.
- **Interactive controls:** strictness (threshold), detector weights and number of retrieved passages can be changed; trust values are recomputed instantly **without calling the models again**.
- **Effective answer:** the answer with the higher overall trust is recommended.
- **RAGTruth evaluation harness:** precision, recall, F1 and accuracy against expert annotations, with checkpointing so long runs can be stopped and resumed.
- **Streamlit web interface** with friendly wording for non-technical users.

## 3. How It Works

```
 documents (data/*.txt)
        |  chunk (400 chars, 50 overlap) + embed (MiniLM)
        v
   ChromaDB (chroma_db/)  <---- question ---->  top-k retrieval
                                                     |
                                       grounded prompt + context
                                         |                    |
                                     Llama 3               Gemini
                                         |                    |
                                  answer -> split into sentences
                                         |
        +--------------------+-----------+-----------+
        v                    v                       v
  Similarity (S)       LLM-as-a-Judge (J)     Self-consistency (C)
  cosine(sentence,     Llama 3 rates support  3 regenerations at
  context)             0.0 / 0.5 / 1.0        temperature 0.7
        +--------------------+-----------+-----------+
                             v
              T = wS*S + wJ*J + wC*C   (refusal sentence = 1.0)
                             v
        Answer trust = minimum sentence trust  ->  flagged if < threshold
```

### The three detectors

| Detector | What it measures | Strength | Blind spot |
|---|---|---|---|
| **Similarity** (`Text match`) | Cosine similarity between the sentence and the retrieved context (`all-MiniLM-L6-v2`) | Cheap; catches off-topic sentences | Measures topic, not truth: a changed number still looks similar |
| **LLM-as-a-Judge** (`AI fact-checker`) | Llama 3, prompted as a strict fact-checker, returns one number from 0 to 1 for how well the context supports the sentence | Reasons about whether a claim is supported | Can itself be wrong; one call per sentence |
| **Self-consistency** (`Answer stability`) | The answer is regenerated 3 times at temperature 0.7; score is the mean pairwise cosine similarity | Reflects model uncertainty | Says nothing about grounding; answer-level, not sentence-level |

The judge reply is parsed defensively: the first number is extracted, clamped to `[0, 1]`, and a neutral `0.5` is used if no number is found.

## 4. Trust Score

For each sentence `s` of an answer `A`:

```
T(s) = w_s * S(s) + w_j * J(s) + w_c * C(A)         with  w_s + w_j + w_c = 1
```

| Parameter | Default |
|---|---|
| Similarity weight `w_s` | **0.3** |
| Judge weight `w_j` | **0.5** |
| Consistency weight `w_c` | **0.2** |
| Decision threshold | **0.5** (flag if trust is strictly below) |
| Regenerations / temperature | 3 / 0.7 |

Rules applied on top of the formula:

1. **Refusal rule.** A sentence that contains a refusal phrase (for example "I don't know", "no information", "not mentioned") gets `T = 1.0`, because declining to answer is correct behaviour when the context lacks the information.
2. **Answer trust is the minimum.** `T(A) = min T(s)`. One unsupported sentence is enough to flag the answer, which matches how RAGTruth defines a hallucinated response.
3. **Weights are normalised.** The sliders are divided by their sum, so any non-negative combination is valid. If all weights are zero, equal weights are used.

**Worked example.** Context: *"The Statue of Liberty is made of copper. It was a gift from France, completed in 1886."* The sentence *"It was designed by Napoleon Bonaparte himself."* is unsupported, so the judge gives `J = 0`. With illustrative `S = 0.60` and `C = 0.95`: `T = 0.3(0.60) + 0.5(0) + 0.2(0.95) = 0.37 < 0.5`, so the sentence and the whole answer are flagged.

**Effect of the default weights.** A judge rating of 1.0 can never push a sentence below 0.5, and a rating of 0.0 is always flagged (unless similarity and consistency are both exactly 1). Similarity and consistency therefore act as tie-breakers for partly supported sentences. Lower the judge weight or raise the strictness if you want them to matter more.

## 5. Tech Stack

| Area | Technology |
|---|---|
| Language | Python 3.10+ |
| RAG framework | LangChain (loaders, text splitter, Chroma wrapper) |
| Vector database | ChromaDB (persistent, `chroma_db/`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional, runs on CPU) |
| Local LLM | Llama 3 (8B) served by [Ollama](https://ollama.com) |
| Cloud LLM | Google Gemini `gemini-3.5-flash-lite` via the `google-genai` SDK |
| Similarity maths | scikit-learn, NumPy |
| Benchmark data | Hugging Face `datasets`, RAGTruth (`wandb/RAGTruth-processed`) |
| Web UI | Streamlit, pandas |

## 6. Project Structure

```
Hallucination_Detection_using-RAG-Pipelines/
|-- app.py                       Streamlit web application
|-- data/                        Knowledge-base documents (11 .txt files)
|-- src/
|   |-- __init__.py
|   |-- ingest.py                Load, chunk, embed and store documents
|   |-- retrieve.py              Top-k similarity search
|   |-- generate.py              Llama 3 answer generation (Ollama)
|   |-- generate_gemini.py       Gemini answer generation (Google Gen AI SDK)
|   |-- trust_score.py           Refusal rule, weighted trust, evaluate_answer
|   |-- compare.py               Command-line Llama 3 vs Gemini bot
|   |-- load_ragtruth.py         RAGTruth loader and binary labels
|   |-- evaluate.py              RAGTruth detection evaluation and threshold sweep
|   |-- evaluate_compare.py      Llama 3 vs Gemini evaluation on RAGTruth
|   |-- paper_results.py         Final metric tables
|   `-- detectors/
|       |-- similarity.py        Sentence splitting + cosine similarity
|       |-- judge.py             LLM-as-a-Judge (Llama 3)
|       `-- consistency.py       Self-consistency sampling
|-- chroma_db/                   (generated) persistent vector store
|-- eval_results.json            (generated) detection results
|-- eval_compare_results.json    (generated) model comparison results
|-- eval_compare_dry_run.json    5-example dry run of the model comparison
|-- requirements.txt
`-- .gitignore                   excludes venv/, chroma_db/, eval files, .env
```

Files marked *(generated)* are created locally when the scripts are run and are excluded from version control.

## 7. Installation

### Prerequisites

- Python **3.10 or newer**
- [Ollama](https://ollama.com) installed and running
- A **Gemini API key** from [Google AI Studio](https://aistudio.google.com) (free tier is enough; optional if you only want Llama 3)
- Minimum: 64-bit quad-core CPU, 8 GB RAM, 10 GB free disk. Recommended: 16 GB RAM. A GPU is optional (it only speeds up Ollama).

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Hallucination_Detection_using-RAG-Pipelines.git
cd Hallucination_Detection_using-RAG-Pipelines

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate            # Windows (PowerShell / CMD)
# source venv/bin/activate       # Linux / macOS

# 3. Install the Python dependencies
pip install -r requirements.txt

# 4. Download the Llama 3 model for Ollama
ollama pull llama3

# 5. Provide the Gemini API key (never commit it)
set GEMINI_API_KEY=<your-key>              # Windows CMD
# $env:GEMINI_API_KEY="<your-key>"         # Windows PowerShell
# export GEMINI_API_KEY=<your-key>         # Linux / macOS

# 6. Build the vector store from data/*.txt
python -m src.ingest
```

`requirements.txt`:

```
langchain-community
langchain-text-splitters
langchain-huggingface
langchain-chroma
chromadb
sentence-transformers
scikit-learn
numpy
pandas
ollama
google-genai
datasets
streamlit
```

> **Note:** the modules import each other with the `src.` prefix, so run scripts **as modules from the project root** (for example `python -m src.ingest`).

## 8. Usage

### Run the web application

```bash
streamlit run app.py
```

The app opens in your browser. See [Section 9](#9-streamlit-application) for a tour.

### Run individual modules

Every module has a small demo block, which is also how the modules were integration-tested.

```bash
python -m src.ingest                  # build the vector store (reports documents and chunks)
python -m src.retrieve                # retrieve chunks for a sample question
python -m src.generate                # Llama 3 answer
python -m src.generate_gemini         # Gemini answer
python -m src.detectors.similarity    # similarity scores for a demo answer
python -m src.detectors.judge         # judge scores for a demo answer
python -m src.detectors.consistency   # three regenerations + consistency score
python -m src.trust_score             # full trust scoring of the demo answer
python -m src.compare                 # interactive Llama 3 vs Gemini bot ("exit" to quit)
python -m src.load_ragtruth           # inspect the benchmark and its labels
```

Demo example used throughout the code: context *"The Statue of Liberty is made of copper. It was a gift from France, completed in 1886."* and answer *"The Statue of Liberty is made of copper. It was designed by Napoleon Bonaparte himself."*. The second sentence is a deliberate hallucination and should be flagged.

### Run the evaluations

```bash
python -m src.evaluate                # detection on the RAGTruth test split -> eval_results.json
python -m src.evaluate_compare        # Llama 3 vs Gemini on RAGTruth queries -> eval_compare_results.json
python -m src.paper_results           # print the final metric tables
```

Both evaluation scripts save a checkpoint every 10 examples and **resume automatically** from the saved file, so you can stop them with `Ctrl+C` and restart later. `evaluate_compare` pauses 4 seconds between examples to respect the Gemini free-tier rate limits.

## 9. Streamlit Application

The sidebar offers:

| Control | Range (default) | Effect |
|---|---|---|
| Strictness (pass mark) | 0.10 – 0.90, step 0.05 (0.50) | An answer is flagged if its lowest sentence trust is below this |
| Text match weight | 0 – 1 (0.30) | Weight of the similarity detector |
| AI fact-checker weight | 0 – 1 (0.50) | Weight of the judge detector |
| Answer stability weight | 0 – 1 (0.20) | Weight of the consistency detector |
| Passages to retrieve | 1 – 8 (5) | Number of chunks passed to both models |

Tabs:

- **Ask & Check.** Type a question (or pick an example), press *Check answers*, and get a trust score and traffic-light verdict for Llama 3 and Gemini, both answers, and a recommendation of the more trustworthy one. *See the details* shows each sentence's three scores, the arithmetic for the weakest sentence and the regenerated answers used for the stability check.
- **Test Results.** Metrics, confusion matrices and threshold sweep from `eval_results.json` and `eval_compare_results.json` (shows a message if the files do not exist yet).
- **How It Works.** A plain-language explanation of the pipeline and the formula.

**Tips for a good demo**

1. Ask *"Who designed the Eiffel Tower?"*: both models answer from the context with high trust.
2. Ask a question outside the knowledge base: both models refuse and receive trust 100% (honest refusals are trusted).
3. Move the strictness and weight sliders: the verdict changes instantly with no new model calls.
4. Open *See the details* to explain exactly why a sentence received its score.

## 10. Evaluation on RAGTruth

[RAGTruth](https://arxiv.org/abs/2401.00396) is a benchmark of RAG responses with expert, word-level hallucination annotations. This project uses the processed release `wandb/RAGTruth-processed` (15,090 training rows, 2,700 test rows).

- **Fields used:** `id`, `query`, `context`, `output` (the annotated response) and `hallucination_labels` (a JSON list of hallucinated spans).
- **Binary label:** `1` if `hallucination_labels` contains at least one span, otherwise `0`.
- **Task:** answer-level binary classification, "hallucinated" is the positive class.
- **Metrics:**

```
Precision = TP / (TP + FP)        Recall   = TP / (TP + FN)
F1        = 2PR / (P + R)         Accuracy = (TP + TN) / (TP + FP + FN + TN)
```

- **`evaluate.py`** scores the *original* RAGTruth response of each test example against its own context, which directly measures how well the framework detects the annotators' hallucinations. The default threshold is 0.5; a sweep from 0.30 to 0.90 shows the precision–recall trade-off.
- **`evaluate_compare.py`** generates new answers with Llama 3 and Gemini for the first 100 test queries and scores each one. **Important:** its ground-truth labels belong to the *original* RAGTruth responses, not to the newly generated answers, so precision and recall there measure *agreement* with those labels, not detection accuracy. Average trust and the fraction of answers flagged are the more meaningful numbers.
- Examples whose scoring fails are recorded with null scores and **excluded** from the metrics.
- Do **not** tune the threshold on the same test results you report. Report the fixed 0.5, or tune on the training split.

### Results

Fill in this table from the output of `python -m src.paper_results` once your evaluation run has finished.

| Metric (threshold 0.5) | Value |
|---|---|
| Examples scored (n) | _fill in_ |
| Precision | _fill in_ |
| Recall | _fill in_ |
| F1-score | _fill in_ |
| Accuracy | _fill in_ |
| TP / FP / FN / TN | _fill in_ |

A 5-example dry run (`eval_compare_dry_run.json`, test ids 24–28) validated the pipeline end to end. It showed that Llama 3 often replies with a refusal (trust exactly 1.0), that Gemini's trust values cluster close to the 0.5 threshold, and that the comparison labels refer to the original responses.

## 11. Knowledge Base

The live demo uses 11 plain-text documents in `data/`, split into **212 chunks** on the final ingestion run.

| File | Topic |
|---|---|
| `StatueLiberity.txt` | Statue of Liberty |
| `Taj mahal.txt` | Taj Mahal |
| `The Statue of Unity is a monumental.txt` | Statue of Unity |
| `EiffelTower.txt` | Eiffel Tower |
| `GreatWallOfChina.txt` | Great Wall of China |
| `Apollo11.txt` | Apollo 11 mission |
| `Photosynthesis.txt` | Photosynthesis |
| `MahatmaGandhi.txt` | Mahatma Gandhi |
| `PythonLanguage.txt` | Python programming language |
| `MachuPicchu.txt` | Machu Picchu |
| `AmazonRainforest.txt` | Amazon rainforest |

To use your own documents, put `.txt` files in `data/` and rebuild the store:

```bash
python -m src.ingest
```

## 12. Testing

| Level | What | Result |
|---|---|---|
| Unit tests | 24 tests of sentence splitting, refusal detection, trust arithmetic, judge parsing, consistency maths, metrics, threshold rule, weight normalisation | All 24 passed |
| Module tests | The `__main__` demo of every module (`python -m src.<module>`) | All 10 ran as expected |
| System tests | 14 UI scenarios (normal use, sliders, empty input, API failure, results tabs) | Run before submission and record the status |
| Benchmark | RAGTruth evaluation | See [Section 10](#10-evaluation-on-ragtruth) |

Robustness checks: unparseable judge output defaults to 0.5; out-of-range values are clamped; empty answers do not crash scoring; division by zero in precision/recall/F1 is guarded; a failing model shows an error card without stopping the app; interrupted evaluations resume from the checkpoint.

## 13. Limitations

- **Judge reliability and cost:** the judge is itself an LLM and can be wrong; under the default weights its verdict is rarely overruled. It is called once per sentence, which makes long answers slow.
- **Answer-level consistency:** it cannot tell which sentence varies between samples.
- **Similarity measures topic, not truth,** and MiniLM truncates long contexts.
- **Refusals are always trusted:** an unhelpful answer is never flagged, and the effective-answer rule may prefer a refusal over a correct but less certain answer.
- **Chunk size:** with 400-character chunks a heading can be separated from the passage that answers it. Larger chunks (for example 800 with 100 overlap) or more retrieved passages help.
- **Simple sentence splitter:** a regular expression that can break at abbreviations such as "Dr." and handles lists poorly.
- **Comparison labels:** see [Section 10](#10-evaluation-on-ragtruth).
- **Evaluation size and API limits:** the full 2,700-example test split takes many hours, and the Gemini free tier has rate and daily limits.
- **Scope:** English plain-text documents only; evaluation on RAGTruth only.

## 14. Future Work

- Learn the detector weights and threshold on the RAGTruth training split (for example with logistic regression), and report results on the untouched test split.
- Sentence-level consistency, in the style of SelfCheckGPT.
- Span-level evaluation using RAGTruth's span annotations.
- Stronger or multiple judges, or a natural-language-inference model.
- Annotate a sample of generated answers so the model comparison has labels that match what was scored.
- Automatic correction of flagged sentences.
- PDF, Word and web inputs; multilingual documents (Hindi, Marathi); deployment as a cloud API.
- Efficiency: batch judge calls, run detectors in parallel, cache repeated computations.

## 15. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run from the project root as a module: `python -m src.ingest` (not `python src\ingest.py`) |
| Ollama connection error | Start Ollama and confirm the model exists with `ollama list`; if missing run `ollama pull llama3` |
| Gemini panel shows an error | Check that `GEMINI_API_KEY` is set in the **same terminal** that launched Streamlit; the free tier may be rate-limited (the app retries and still shows Llama 3's result) |
| App says the knowledge base is empty or missing | Run `python -m src.ingest` to create `chroma_db/` |
| Answers do not reflect edited documents | Re-run `python -m src.ingest`; delete `chroma_db/` first if you removed documents |
| Results tabs say a JSON file was not found | Run `python -m src.evaluate` and `python -m src.evaluate_compare` first |
| `LangChainDeprecationWarning` messages | Harmless; they come from the LangChain package migration and do not affect results |
| First start is slow | The embedding model is downloaded and cached on the first run |

## 16. References

1. P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," NeurIPS, 2020.
2. C. Niu et al., "RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models," ACL, 2024.
3. S. Es et al., "RAGAS: Automated Evaluation of Retrieval Augmented Generation," EACL (System Demonstrations), 2024.
4. Z. Ji et al., "Survey of Hallucination in Natural Language Generation," ACM Computing Surveys, 2023.
5. L. Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena," NeurIPS, 2023.
6. X. Wang et al., "Self-Consistency Improves Chain of Thought Reasoning in Language Models," ICLR, 2023.
7. P. Manakul, A. Liusie and M. J. F. Gales, "SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models," EMNLP, 2023.
8. N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," EMNLP-IJCNLP, 2019.
9. W. Wang et al., "MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers," NeurIPS, 2020.
10. Llama Team, Meta AI, "The Llama 3 Herd of Models," 2024, arXiv:2407.21783.
11. Weights & Biases, "RAGTruth-processed dataset," Hugging Face: <https://huggingface.co/datasets/wandb/RAGTruth-processed>

The full list of 39 references is in the project report.

## 17. Acknowledgements

We thank our project guide **Ms. Ashwini A. Todkar**, the Head of the Department **Dr. Suhel S. Sayyad**, and our Director **Dr. L. Y. Waghmode** of Annasaheb Dange College of Engineering and Technology, Ashta, for their guidance and support. We also acknowledge the open-source community behind LangChain, ChromaDB, Sentence-Transformers, Ollama and Streamlit, the Meta AI team for Llama 3, and the authors of the RAGTruth benchmark.

---

*This project is an academic work. Do not commit API keys: keep `GEMINI_API_KEY` in an environment variable and `.env` files out of version control.*
