import json
import random
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from ollama import Client

from llm.ollama_llm import OLLAMA_BASE_URL, OLLAMA_TIMEOUT
from question_gen.records import parse_question_lines, parse_question_list

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
MODES = ("single", "batch", "graded")

# graded: one L1/L2/L3 triple per passage (the benchmark format).
GRADED_PROMPT = """Generate three questions from this ASAM OpenSCENARIO passage.
Use only the supplied passage. Give one question at each level.
L1 (Easy) asks for a fact or definition.
L2 (Medium) asks for an explanation or comparison.
L3 (High) asks for application or analysis.

{{chunk}}

Return a JSON array with question, answer, level, and type in each object.
"""

OPTIONS = {
    "single": {"temperature": 0.4, "top_p": 0.9, "num_predict": 700},
    "batch": {"temperature": 0.4, "top_p": 0.9, "num_predict": 700},
    "graded": {"temperature": 0.5, "num_predict": 1024},
}


def default_template(mode):
    if mode == "graded":
        return GRADED_PROMPT
    name = "qa_prompt_batch.txt" if mode == "batch" else "qa_prompt.txt"
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def placeholder(mode):
    return "{{batch_chunks}}" if mode == "batch" else "{{chunk}}"


def generate_batch(batch, *, model, template, mode):
    """Ask the model for questions on a batch of (row, passage) pairs."""
    client = Client(host=OLLAMA_BASE_URL, timeout=OLLAMA_TIMEOUT)
    if mode == "batch":
        passages = "\n\n".join(f"=== CHUNK {index} ===\n{row['text']}" for index, row in batch)
        prompt = template.replace("{{batch_chunks}}", passages)
    else:
        prompt = template.replace("{{chunk}}", batch[0][1]["text"])

    response = client.generate(model=model, prompt=prompt, options=OPTIONS[mode])["response"]
    questions = parse_question_list(response) if mode == "graded" else parse_question_lines(response)
    sources = dict(batch)
    results = []
    for question in questions:
        if mode == "batch":
            # The model reports which chunk each question came from.
            try:
                index = int(question["chunk_id"])
                source = sources[index]
            except (KeyError, TypeError, ValueError):
                continue
        else:
            index, source = batch[0]
        question.update(
            source_chunk_id=source.get("id"),
            source_chunk_index=index,
            relevant_chunk=source["text"],
            source_model=model,
        )
        results.append(question)
    return results


def generate_questions(metadata, output, *, mode, model, template, limit, batch_size=1, workers=1, seed=None):
    """Write up to `limit` questions to `output` as JSONL and return the count."""
    minimum_length = 101 if mode == "graded" else 1
    chunks = [(i, row) for i, row in enumerate(metadata) if len(row.get("text", "").strip()) >= minimum_length]
    if not chunks:
        raise ValueError("No usable passages.")
    if seed is not None:
        random.Random(seed).shuffle(chunks)

    batches = [chunks[start:start + batch_size] for start in range(0, len(chunks), batch_size)]
    generate = partial(generate_batch, model=model, template=template, mode=mode)
    output.parent.mkdir(parents=True, exist_ok=True)
    generated = 0
    with ThreadPoolExecutor(workers) as executor, output.open("w", encoding="utf-8", newline="\n") as file:
        for start in range(0, len(batches), workers):
            for questions in executor.map(generate, batches[start:start + workers]):
                for question in questions[:limit - generated]:
                    file.write(json.dumps(question, ensure_ascii=False) + "\n")
                    generated += 1
                file.flush()
                print(f"{generated}/{limit} questions", end="\r", flush=True)
            if generated >= limit:
                break
    print()
    return generated
