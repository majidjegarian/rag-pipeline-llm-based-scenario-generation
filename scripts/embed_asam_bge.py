"""Step 2: embed chunks with BGE-large and save normalized vectors plus metadata."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm.corpus import DATA_SOURCES, EMBEDDING_MODEL, get_chunk_path, get_data_paths, load_metadata  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=DATA_SOURCES, default="standard")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--emb-output", type=Path)
    parser.add_argument("--meta-output", type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    chunks = load_metadata(args.input or get_chunk_path(args.size))
    if not chunks:
        parser.error("The chunks file is empty.")

    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(
        [f"passage: {chunk['text']}" for chunk in chunks],
        batch_size=args.batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    paths = get_data_paths(args.size)
    emb_path = args.emb_output or Path(paths["embeddings"])
    meta_path = args.meta_output or Path(paths["metadata"])
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, embeddings.astype(np.float32, copy=False))
    # Metadata rows stay aligned with embedding rows.
    with meta_path.open("w", encoding="utf-8", newline="\n") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"Wrote {len(chunks)} embeddings to {emb_path} and metadata to {meta_path}")


if __name__ == "__main__":
    main()
