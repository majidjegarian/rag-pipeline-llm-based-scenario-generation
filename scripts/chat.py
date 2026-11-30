"""Ask questions about ASAM OpenSCENARIO from the terminal.

Examples:
    python scripts/chat.py
    python scripts/chat.py --question "When does an event start?"
    python scripts/chat.py --llm all --retriever vrsd
    python scripts/chat.py --retrieve-only
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm.corpus import DATA_SOURCES, get_data_paths, load_metadata  # noqa: E402
from llm.factory import OLLAMA_MODELS, create_llm  # noqa: E402
from llm.prompt_builder import build_prompt  # noqa: E402
from retrievers import RETRIEVERS  # noqa: E402


def read_questions():
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if question.lower() in {"exit", "quit", "q"}:
            return
        if question:
            yield question


def show_chunks(engine, indices):
    for rank, index in enumerate(indices, 1):
        row = engine.metadata[index]
        print(f"\n[{rank}] {row.get('id', index)}\n{row['text']}")


def answer(engine, question, args):
    indices = engine.retrieve(question)
    if not indices:
        print("No relevant chunks found.")
        return
    if args.retrieve_only:
        show_chunks(engine, indices)
        return

    print(f"Chunks: {', '.join(engine.metadata[i].get('id', str(i)) for i in indices)}")
    prompt = build_prompt(question, [engine.metadata[i]["text"] for i in indices])
    models = list(OLLAMA_MODELS) if args.llm == "all" else [args.llm]
    # All models see the same retrieved context.
    for model in models:
        if len(models) > 1:
            print(f"\n== {model} ==")
        try:
            print(f"\n{create_llm(model).generate(prompt)}")
        except Exception as error:
            print(f"Generation failed: {error}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--question", help="Answer one question and exit")
    parser.add_argument("--llm", choices=[*OLLAMA_MODELS, "all"], default="mistral")
    parser.add_argument("--retriever", choices=RETRIEVERS, default="mmr05")
    parser.add_argument("--size", choices=DATA_SOURCES, default="standard", help="Chunk set")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--faiss-topn", type=int, default=20)
    parser.add_argument("--vrsd-alpha", type=float, default=0.2)
    parser.add_argument("--retrieve-only", action="store_true", help="Print chunks without calling an LLM")
    args = parser.parse_args()

    from llm.rag_engine import RAGEngine

    paths = get_data_paths(args.size)
    engine = RAGEngine(
        index_path=paths["index"],
        emb_path=paths["embeddings"],
        meta=load_metadata(paths["metadata"]),
        retriever=args.retriever,
        topk=args.topk,
        faiss_topn=args.faiss_topn,
        llm_spec="mistral" if args.llm == "all" else args.llm,
        alpha=args.vrsd_alpha,
    )

    if args.question:
        answer(engine, args.question, args)
        return
    print("Type exit to quit.")
    for question in read_questions():
        answer(engine, question, args)


if __name__ == "__main__":
    main()
