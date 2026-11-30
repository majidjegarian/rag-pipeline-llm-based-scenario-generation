from question_gen.records import parse_question_list, write_questions

JSON_TASK = (
    "Generate five distinct technical questions and answers. Include a supporting quote "
    "in the annotation field. Return only a JSON array with question, answer, and annotation in each object."
)
TEXT_TASK = "Generate up to 100 short technical question-answer pairs using Q: and A: lines."


def parse_pairs(text):
    """Parse 'Q: ...' / 'A: ...' line pairs."""
    pairs = []
    question = ""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Q:"):
            question = line[2:].strip()
        elif line.startswith("A:") and question:
            answer = line[2:].strip()
            if answer:
                pairs.append({"question": question, "answer": answer})
            question = ""
    return pairs


def generate_for_sections(engine, sections, out_dir, *, json_format=True):
    """Retrieve context for each section file and ask the engine's LLM for questions."""
    task, parse = (JSON_TASK, parse_question_list) if json_format else (TEXT_TASK, parse_pairs)
    total = 0
    for section in sections:
        text = section.read_text(encoding="utf-8").strip()
        if not text:
            continue
        indices = engine.retrieve(text)
        if not indices:
            continue
        context = "\n\n".join(engine.metadata[index]["text"] for index in indices)
        prompt = (
            "Use only the passages below to answer questions about ASAM OpenSCENARIO.\n"
            f"{task}\n\nSection: {section.stem}\n{text}\n\nPassages:\n{context}"
        )
        questions = parse(engine.llm.generate(prompt))
        for question in questions:
            question.update(section=section.stem, relevant_chunk=context, source_model=engine.llm.model)
        if questions:
            output = write_questions(out_dir / f"{section.stem}.jsonl", questions, mode="w")
            print(f"Saved {len(questions)} questions to {output}")
        total += len(questions)
    return total
