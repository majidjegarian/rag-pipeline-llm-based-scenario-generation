import json
import os
from pathlib import Path

EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
DATA_SOURCES = ("standard", "small", "large")

# Override with ASAM_DATA_ROOT to use an index stored elsewhere.
DATA_ROOT = Path(
    os.getenv("ASAM_DATA_ROOT", Path(__file__).resolve().parents[1] / "data")
).expanduser().resolve()
SOURCE_HTML = DATA_ROOT / "source" / "asam_user_guide.html"


def get_chunk_path(data_source="standard"):
    suffix = "" if data_source == "standard" else f"_{data_source}"
    return Path(DATA_ROOT) / "chunking_data" / f"chunks_asam{suffix}.jsonl"


def get_data_paths(data_source="standard"):
    if data_source not in DATA_SOURCES:
        raise ValueError(f"Unknown data source: {data_source}")
    root = Path(DATA_ROOT)
    return {
        "index": str(root / "faiss" / f"asam_{data_source}.index"),
        "embeddings": str(root / "embeddings" / f"asam_emb_{data_source}.npy"),
        "metadata": str(root / "embeddings" / f"asam_meta_{data_source}.jsonl"),
    }


def load_metadata(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]
