"""Generate question-answer pairs from indexed ASAM passages with an Ollama model.

Modes:
    single  one passage per prompt, JSONL output (prompts/qa_prompt.txt)
    batch   several passages per prompt (prompts/qa_prompt_batch.txt)
    graded  one L1/L2/L3 triple per passage, as used for the benchmark
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm.corpus import DATA_SOURCES, get_data_paths, load_metadata  # noqa: E402
from question_gen.passages import MODES, default_template, generate_questions, placeholder  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "question_gen" / "output"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected an integer greater than zero.")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=MODES, default="graded")
    parser.add_argument("--model", default="mistral", help="Ollama model tag")
    parser.add_argument("--size", choices=DATA_SOURCES, default="standard", help="Chunk set")
    parser.add_argument("--prompt", type=Path, help="Custom prompt template")
    parser.add_argument("--limit", type=positive_int, default=100)
    parser.add_argument("--batch-size", type=positive_int, help="Passages per prompt (batch mode, default 5)")
    parser.add_argument("--workers", type=positive_int, default=1, help="Parallel Ollama requests")
    parser.add_argument("--seed", type=int, help="Shuffle passages with this seed")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    batch_size = args.batch_size or (5 if args.mode == "batch" else 1)
    if args.mode != "batch" and batch_size != 1:
        parser.error("--batch-size only applies to batch mode.")

    template = args.prompt.read_text(encoding="utf-8") if args.prompt else default_template(args.mode)
    if placeholder(args.mode) not in template:
        parser.error(f"The prompt must include {placeholder(args.mode)}.")

    output = args.out or OUTPUT_DIR / f"{args.mode}_{args.model.replace(':', '_')}.jsonl"
    try:
        count = generate_questions(
            load_metadata(get_data_paths(args.size)["metadata"]),
            output,
            mode=args.mode,
            model=args.model,
            template=template,
            limit=args.limit,
            batch_size=batch_size,
            workers=args.workers,
            seed=args.seed,
        )
    except Exception as error:
        parser.exit(1, f"Generation failed: {error}\n")

    print(f"Saved {count} questions to {output}")
    return 0 if count else 1


if __name__ == "__main__":
    raise SystemExit(main())
