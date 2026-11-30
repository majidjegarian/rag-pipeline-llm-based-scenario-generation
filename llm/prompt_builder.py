def build_prompt(question: str, chunks: list[str]) -> str:
    """Grounded prompt that restricts the answer to the retrieved passages."""
    context = "\n\n-----\n\n".join(chunks)
    return f"""
You are a technical expert in the ASAM OpenSCENARIO (OSC) standard.

Your task is to answer the question strictly using the CONTEXT.
Only use facts that appear inside the provided context.
Do NOT invent details, do NOT generalize beyond the specification.

If the answer cannot be derived from the context, reply exactly:
"Not found in ASAM specification."

---

QUESTION:
{question}

---

CONTEXT (from ASAM OpenSCENARIO specification):
{context}

---

INSTRUCTIONS FOR YOUR ANSWER:
- Be concise and technically accurate.
- Cite terminology exactly as used in the standard.
- If describing behavior or relationships, stay within context facts.
- If context contains multiple relevant parts, synthesize them.

---

FINAL ANSWER:
""".strip()
