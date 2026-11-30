"""Step 3: build an exact inner-product FAISS index (cosine on normalized vectors)."""

import argparse
import sys
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm.corpus import DATA_SOURCES, get_data_paths, load_metadata  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=DATA_SOURCES, default="standard")
    parser.add_argument("--emb", type=Path)
    parser.add_argument("--meta", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    paths = get_data_paths(args.size)
    embeddings = np.load(args.emb or paths["embeddings"])
    metadata = load_metadata(args.meta or paths["metadata"])
    if embeddings.ndim != 2 or embeddings.size == 0:
        parser.error("Expected a nonempty 2D embedding matrix.")
    if len(metadata) != embeddings.shape[0]:
        parser.error("Embedding and metadata row counts must match.")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(np.ascontiguousarray(embeddings, dtype=np.float32))
    output = args.out or Path(paths["index"])
    output.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output))
    print(f"Wrote {index.ntotal} vectors to {output}")


if __name__ == "__main__":
    main()
