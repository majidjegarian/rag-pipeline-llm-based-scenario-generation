"""Generate questions per guide section, grounded in retrieved passages.

Run scripts/extract_sections.py first to create the section files.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm.corpus import DATA_SOURCES, get_data_paths, load_metadata  # noqa: E402
from llm.factory import OLLAMA_MODELS  # noqa: E402
from question_gen.sections import generate_for_sections  # noqa: E402
from retrievers import RETRIEVERS  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--section-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/questions/sections"))
    parser.add_argument("--format", choices=["json", "text"], default="json")
    parser.add_argument("--llm", choices=list(OLLAMA_MODELS), default="mistral")
    parser.add_argument("--retriever", choices=RETRIEVERS, default="vrsd")
    parser.add_argument("--size", choices=DATA_SOURCES, default="standard", help="Chunk set")
    parser.add_argument("--chunks", type=int, default=15, help="Passages per section")
    args = parser.parse_args()

    sections = sorted(args.section_dir.glob("*.txt"))
    if not sections:
        parser.error(f"No section files found in {args.section_dir}.")

    from llm.rag_engine import RAGEngine

    paths = get_data_paths(args.size)
    engine = RAGEngine(
        index_path=paths["index"],
        emb_path=paths["embeddings"],
        meta=load_metadata(paths["metadata"]),
        retriever=args.retriever,
        topk=args.chunks,
        faiss_topn=max(args.chunks * 3, 50),
        llm_spec=args.llm,
    )
    total = generate_for_sections(engine, sections, args.out, json_format=args.format == "json")
    print(f"Generated {total} questions.")
    return 0 if total else 1


if __name__ == "__main__":
    raise SystemExit(main())
