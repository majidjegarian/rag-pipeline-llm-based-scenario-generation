# RAG Pipeline for LLM-Based Scenario Generation (ASAM OpenSCENARIO)

[![tests](https://github.com/majidjegarian/rag-pipeline-llm-based-scenario-generation/actions/workflows/tests.yml/badge.svg)](https://github.com/majidjegarian/rag-pipeline-llm-based-scenario-generation/actions/workflows/tests.yml)
[![python: 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![paper: IAVVC 2025](https://img.shields.io/badge/paper-IAVVC%202025-b31b1b)](https://doi.org/10.1109/IAVVC61942.2025.11219551)

[![RAG: retrieval-augmented generation](https://img.shields.io/badge/RAG-retrieval--augmented%20generation-6f42c1)](#how-it-works)
[![embeddings: BGE-large | sentence-transformers](https://img.shields.io/badge/embeddings-BGE--large%20%7C%20sentence--transformers-FFD21E?logo=huggingface)](#how-it-works)
[![retrieval: MMR | VRSD reranking](https://img.shields.io/badge/retrieval-MMR%20%7C%20VRSD%20reranking-1f6feb)](#how-it-works)
[![local LLMs: Llama 3.1 | Mistral | DeepSeek-R1](https://img.shields.io/badge/local%20LLMs-Llama%203.1%20%7C%20Mistral%20%7C%20DeepSeek--R1-0467DF?logo=meta&logoColor=white)](#how-it-works)
[![Streamlit: chat and evaluation apps](https://img.shields.io/badge/Streamlit-chat%20and%20evaluation%20apps-FF4B4B?logo=streamlit&logoColor=white)](#web-apps)
[![ASAM: OpenSCENARIO](https://img.shields.io/badge/ASAM-OpenSCENARIO-555)](#how-it-works)

Retrieval-augmented question answering over the ASAM OpenSCENARIO V1.1.0 User Guide, using local LLMs.

**[Watch the demo video](https://drive.google.com/file/d/1_VoNuxFjbxbEpOaoTVvfij5bcSr15kp2/view?usp=sharing)**: the chat app answering questions about the standard, with retrieved passages and a comparison of models and retrievers.

## About the PhD thesis

This repository is a component of my PhD thesis at the Institute of Product Engineering (IPEK), Karlsruhe Institute of Technology (KIT). The thesis develops an end-to-end framework that uses large language models to turn a natural-language request, such as *"design a critical scenario at an intersection"*, into a simulation-ready driving scenario for validating automated vehicles. A chatbot passes the request to three modules. The **Scenario Designer** creates an abstract scenario with actors, behaviors and environment. The **Scenario Developer** refines it into a parameter-complete concrete scenario. The **Scenario Compiler** writes standard-compliant ASAM OpenSCENARIO (.xosc) and OpenDRIVE (.xodr) files. The Scenario Developer is an AI agent that combines chain-of-thought reasoning with retrieval: it derives a step-by-step guideline from the standard, queries the documentation whenever its knowledge is insufficient, and applies the guideline to the abstract scenario. Because the standard is retrieved rather than hard-coded, the framework can follow different standards and versions. The framework and the Scenario Developer are published at IAVVC 2025, and the Scenario Compiler at SII 2026 (see [Publications](#publications)).

![Framework overview](docs/images/framework_overview.png)

This repository contains the **RAG subsystem**, which supplies the framework with knowledge from the ASAM OpenSCENARIO documentation. Its benchmark and dashboards are in a separate repository: [rag-evaluation-pipeline-llm-based-scenario-generation](https://github.com/majidjegarian/rag-evaluation-pipeline-llm-based-scenario-generation). The Scenario Compiler is in [scenario-compiler-llm-based-scenario-generation](https://github.com/majidjegarian/scenario-compiler-llm-based-scenario-generation). The Chatbot and Scenario Designer are in [scenario-designer-llm-based-scenario-generation](https://github.com/majidjegarian/scenario-designer-llm-based-scenario-generation). A related project, [AVVA](https://github.com/majidjegarian/avva-gamified-automated-vehicle-validation), collects critical scenarios from people playing a video game instead of generating them.

> **Why this repository is new:** the main thesis project is confidential and hosted on a private Git server. This repository and other components were prepared separately for public access, so their commit history starts recently.

## How it works

The pipeline has two layers. Layer 1 builds the knowledge base offline. Layer 2 answers queries.

![RAG architecture](docs/images/rag_architecture.png)

**Layer 1: knowledge base**

1. **Cleaning.** The HTML user guide is reduced to headings, paragraphs and list items. Navigation and layout markup are removed.
2. **Chunking.** Each heading section is split into overlapping token windows (`cl100k_base`). Windows never cross section boundaries. There are three presets:

   | Chunk set | Window | Overlap | Chunks |
   | --- | --- | --- | --- |
   | small | 250 tokens | 40 | 281 |
   | standard | 400 tokens | 60 | 212 |
   | large | 600 tokens | 80 | 177 |

3. **Embedding.** Chunks are encoded with [`BAAI/bge-large-en-v1.5`](https://huggingface.co/BAAI/bge-large-en-v1.5) (1024 dimensions) and L2-normalized.
4. **Indexing.** Vectors are stored in an exact FAISS inner-product index. On normalized vectors, inner product equals cosine similarity.

**Layer 2: retrieval and generation**

1. The query is embedded with the same model.
2. FAISS returns the top-N candidates (default N = 20).
3. A reranker picks the final top-k chunks (default k = 5):
   - **MMR** (Maximal Marginal Relevance) picks, at each step, the chunk that maximizes
     `λ · sim(q, d) − (1 − λ) · max sim(d, selected)`. Three settings are available: λ = 0 (diversity), λ = 0.5 (balanced) and λ = 1 (relevance).
   - **VRSD** ranks by cosine relevance minus `α · var(embedding)` (default α = 0.2). On unit-length embeddings the variance term is small, so VRSD ranks almost like MMR λ = 1.
4. The chunks and the question go into a grounded prompt. A local Ollama model answers: Mistral 7B, DeepSeek-R1 7B or Llama 3.1 8B.

## Repository layout

```
llm/                 engine, prompt, Ollama client, corpus paths
retrievers.py        MMR and VRSD
webui/               chat app (single model, model comparison, retriever comparison)
question_webui/      question generator app
evaluation_webui/    per-question retriever evaluation app
evaluation/          metrics, evaluator, question loader
question_gen/        question generation from passages and sections
scripts/             indexing and command-line tools
data/                chunk sets, embeddings, FAISS indexes, sample questions
tests/
run.py               app launcher
```

## Setup

Requires Python 3.10 or later (tested with 3.12) and [Ollama](https://ollama.com/).

```sh
git clone https://github.com/majidjegarian/rag-pipeline-llm-based-scenario-generation.git
cd rag-pipeline-llm-based-scenario-generation
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Pull the models and keep Ollama running:

```sh
ollama pull mistral:latest
ollama pull deepseek-r1:7b
ollama pull llama3.1:8b
```

The first query downloads the BGE model (about 1.3 GB). The chunk sets and indexes are included, so no indexing step is needed.

## Usage

### Web apps

```sh
python run.py chat
```

Open http://localhost:8501 and ask, for example, *When does an event start in OpenSCENARIO?*

| Command | App | Port |
| --- | --- | --- |
| `python run.py chat` | Chat, LLM comparison, retriever comparison | 8501 |
| `python run.py questions` | Generate L1–L3 questions from passages | 8502 |
| `python run.py evaluate` | Evaluate one question across retrievers | 8503 |

Use `--port` to change the port. To try the evaluation app, upload `data/questions/sample_questions.jsonl`.

The evaluation apps score answers with simple word-overlap metrics. They are meant for comparing settings quickly, not for reproducing the benchmark.

### Command line

```sh
# Interactive chat
python scripts/chat.py --llm mistral --retriever mmr05

# One question, answered by all three models from the same context
python scripts/chat.py --llm all --question "What is a ManeuverGroup?"

# Retrieval only, no LLM
python scripts/chat.py --retrieve-only --retriever vrsd --size large

# Evaluate models on a question file
python scripts/evaluate_llms.py --questions data/questions/sample_questions.jsonl --output results/run1

# Generate L1/L2/L3 questions from passages
python scripts/generate_questions.py --mode graded --model mistral --limit 100 --seed 42
```

Each script prints its options with `--help`.

### Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_TIMEOUT` | `1200` | Request timeout in seconds |
| `ASAM_DATA_ROOT` | `data` | Location of chunk sets and indexes |

## Rebuilding the index

The user guide itself is not included because it is copyright ASAM e.V. Get the ASAM OpenSCENARIO V1.1.0 User Guide from [asam.net](https://www.asam.net/standards/detail/openscenario/) and save the HTML page as `data/source/asam_user_guide.html`. Then run:

```sh
python scripts/chunk_asam.py --size standard
python scripts/embed_asam_bge.py --size standard
python scripts/build_faiss_index.py --size standard
```

Repeat with `--size small` and `--size large`. Chunking is deterministic: with the V1.1.0 guide it reproduces the bundled chunk files exactly.

## Tests

```sh
python -m unittest
```

The tests need no Ollama server or model download. They cover the retrievers, engine, metrics, question parsing, chunker and index consistency.

## Publications

The thesis framework is described in the following papers. If you use this work, please cite them.

- M. Jegarian, S. Hanifehbakkheyrabadi, J. Freyer, K. Bause and T. Düser, "Integrating RAG and Reasoning for the Realization of a Concrete Driving Scenario within an LLM-Based Framework," *2025 IEEE International Automated Vehicle Validation Conference (IAVVC)*, 2025. [doi:10.1109/IAVVC61942.2025.11219551](https://doi.org/10.1109/IAVVC61942.2025.11219551)
- M. Jegarian, A. K. Esfahani, K. Bause and T. Düser, "A LLM-Assisted Compiler for Generating Standard-Compliant Driving Scenarios from Natural Language," *2026 IEEE/SICE International Symposium on System Integration (SII)*, pp. 1161–1167, 2026. [doi:10.1109/SII64115.2026.11404441](https://doi.org/10.1109/SII64115.2026.11404441)

```bibtex
@inproceedings{jegarian2025rag,
  title     = {Integrating RAG and Reasoning for the Realization of a Concrete Driving Scenario within an LLM-Based Framework},
  author    = {Jegarian, Majid and Hanifehbakkheyrabadi, Shahrzad and Freyer, Jonas and Bause, Katharina and D{\"u}ser, Tobias},
  booktitle = {2025 IEEE International Automated Vehicle Validation Conference (IAVVC)},
  pages     = {1--8},
  year      = {2025},
  doi       = {10.1109/IAVVC61942.2025.11219551}
}

@inproceedings{jegarian2026compiler,
  title     = {A LLM-Assisted Compiler for Generating Standard-Compliant Driving Scenarios from Natural Language},
  author    = {Jegarian, Majid and Esfahani, Amir K. and Bause, Katharina and D{\"u}ser, Tobias},
  booktitle = {2026 IEEE/SICE International Symposium on System Integration (SII)},
  pages     = {1161--1167},
  year      = {2026},
  doi       = {10.1109/SII64115.2026.11404441}
}
```

## License

The code is released under the [MIT License](LICENSE). The ASAM OpenSCENARIO User Guide and the text derived from it (chunk files and indexes in `data/`) remain copyright ASAM e.V.
