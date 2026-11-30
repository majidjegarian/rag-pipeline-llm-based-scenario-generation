# ASAM OpenSCENARIO RAG

Retrieval-augmented question answering over the ASAM OpenSCENARIO V1.1.0 User Guide, using local LLMs.

This repository contains the RAG subsystem of an LLM-based framework that turns natural-language requests into executable driving scenarios. The RAG subsystem supplies the framework with knowledge from the standard. It was developed as part of a thesis at the Institute of Product Engineering (IPEK), Karlsruhe Institute of Technology (KIT), and is described in the IAVVC 2025 paper listed under [Citation](#citation).

The benchmark results and their dashboards are in a separate repository: [asam-rag-evaluation](https://github.com/majidjegarian/asam-rag-evaluation).

![Framework overview](docs/images/framework_overview.png)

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
git clone https://github.com/majidjegarian/asam-rag.git
cd asam-rag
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

## Citation

```bibtex
@inproceedings{jegarian2025rag,
  title     = {Integrating RAG and Reasoning for the Realization of a Concrete Driving Scenario within an LLM-Based Framework},
  author    = {Jegarian, Majid and Hanifehbakkheyrabadi, Shahrzad and Freyer, Jonas and Bause, Katharina and D{\"u}ser, Tobias},
  booktitle = {2025 IEEE International Automated Vehicle Validation Conference (IAVVC)},
  year      = {2025},
  doi       = {10.1109/IAVVC61942.2025.11219551}
}
```

## License

The code is released under the [MIT License](LICENSE). The ASAM OpenSCENARIO User Guide and the text derived from it (chunk files and indexes in `data/`) remain copyright ASAM e.V.
