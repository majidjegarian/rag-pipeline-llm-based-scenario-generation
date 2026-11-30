"""Evaluate one or more Ollama models on a JSONL file of reference questions."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.questions import load_from_file  # noqa: E402
from llm.corpus import DATA_SOURCES  # noqa: E402
from llm.factory import OLLAMA_MODELS  # noqa: E402
from retrievers import RETRIEVERS  # noqa: E402

SUMMARY_COLUMNS = ["correctness", "faithfulness", "hallucination", "precision", "recall", "diversity"]


def evaluate_model(llm, questions, retriever, data_source, topk):
    from evaluation.evaluator import MultiRetrieverEvaluator

    evaluator = MultiRetrieverEvaluator(data_source=data_source, llm_spec=llm, topk=topk)
    rows = []
    for number, item in enumerate(questions, start=1):
        result = evaluator.evaluate_single_retriever(
            item["question"], item["answer"], item.get("relevant_chunk", ""), retriever
        )
        if not result["success"]:
            print(f"{llm}, question {number}: {result['error']}", file=sys.stderr)
            continue
        metrics = result["metrics"]
        rows.append({
            "llm": llm,
            "question_id": number,
            "question": item["question"],
            "gt_answer": item["answer"],
            "generated_answer": result["answer"],
            "level": item.get("level", ""),
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1_retrieval"],
            "diversity": metrics["diversity"],
            "correctness": metrics["answer_correctness"],
            "faithfulness": metrics["faithfulness"],
            "hallucination": metrics["hallucination"],
        })
        print(f"{llm}: {number}/{len(questions)}", end="\r", flush=True)
    print()
    return rows


def summarize(frame):
    summary = frame.groupby("llm")[SUMMARY_COLUMNS].mean()
    # Weighted score used to rank models in the report.
    summary["overall"] = (
        0.3 * summary["correctness"]
        + 0.3 * summary["faithfulness"]
        + 0.2 * (1 - summary["hallucination"])
        + 0.1 * summary["precision"]
        + 0.1 * summary["recall"]
    )
    lines = [
        f"Questions: {frame['question_id'].nunique()}",
        f"Models: {len(summary)}",
        f"Completed evaluations: {len(frame)}",
        "",
        summary.to_string(float_format="{:.2%}".format),
        "",
        f"Highest weighted score: {summary['overall'].idxmax()}",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True, help="JSONL with question, answer, relevant_chunk")
    parser.add_argument("--llms", nargs="+", choices=list(OLLAMA_MODELS), default=list(OLLAMA_MODELS))
    parser.add_argument("--retriever", choices=RETRIEVERS, default="mmr05")
    parser.add_argument("--size", choices=DATA_SOURCES, default="standard", help="Chunk set")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--output", type=Path, default=Path("results/llm_comparison"), help="Output path prefix")
    args = parser.parse_args()
    if args.topk < 1 or (args.max_questions is not None and args.max_questions < 1):
        parser.error("--topk and --max-questions must be positive.")

    try:
        questions = load_from_file(args.questions)[:args.max_questions]
    except ValueError as error:
        parser.error(str(error))
    if not questions:
        parser.error("No questions found.")

    rows = []
    for llm in args.llms:
        try:
            rows.extend(evaluate_model(llm, questions, args.retriever, args.size, args.topk))
        except Exception as error:
            print(f"{llm}: {error}", file=sys.stderr)
    if not rows:
        parser.exit(1, "No evaluations completed.\n")

    frame = pd.DataFrame(rows)
    report = summarize(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(f"{args.output}.csv", index=False)
    Path(f"{args.output}_summary.txt").write_text(report, encoding="utf-8")
    print(report)

    expected = len(questions) * len(args.llms)
    print(f"Completed {len(rows)} of {expected} evaluations. Saved {args.output}.csv")
    return int(len(rows) < expected)


if __name__ == "__main__":
    raise SystemExit(main())
