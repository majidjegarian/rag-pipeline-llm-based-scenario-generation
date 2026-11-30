import random
import sys
from pathlib import Path

import streamlit as st
from ollama import Client

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm.corpus import DATA_ROOT, load_metadata  # noqa: E402
from llm.ollama_llm import OLLAMA_BASE_URL, OLLAMA_TIMEOUT  # noqa: E402
from question_gen.records import parse_question_list, write_questions  # noqa: E402
from question_webui.eval_report import show_evaluation_report  # noqa: E402
from question_webui.evaluation import show_evaluation_interface  # noqa: E402

EMBEDDINGS_DIR = Path(DATA_ROOT) / "embeddings"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
PROMPT = """Generate three distinct question-answer pairs using only the passage.
Cover its main topic and specific details. Give one question per level:
- L1 (Easy): recall, definition, or identification.
- L2 (Medium): explanation or comparison.
- L3 (High): application, analysis, or evaluation.

Passage:
{{chunk}}

Return a JSON array. Each object needs question, answer, level, and type.
"""


def get_ollama_models(client):
    result = client.list()
    models = result["models"] if isinstance(result, dict) else result.models
    names = []
    for model in models:
        if isinstance(model, dict):
            name = model.get("model") or model.get("name")
        else:
            name = getattr(model, "model", None) or getattr(model, "name", None)
        if name:
            names.append(name)
    return sorted(set(names))


def generate_questions(client, model, source, prompt):
    response = client.generate(
        model=model, prompt=prompt.replace("{{chunk}}", source["text"]), options={"temperature": 0.7}
    )["response"]
    questions = parse_question_list(response)
    for question in questions:
        # Keep provenance so the question can be evaluated later.
        question.update(
            relevant_chunk=source["text"],
            source_chunk_id=source.get("id"),
            source_dataset=source["dataset"],
            source_model=model,
        )
    return questions, response


def get_chunks(dataset):
    return [
        {**chunk, "dataset": dataset}
        for chunk in load_metadata(EMBEDDINGS_DIR / dataset)
        if chunk.get("text", "").strip()
    ]


def run_batch(client, model, dataset, target_count):
    chunks = [chunk for chunk in get_chunks(dataset) if len(chunk["text"]) > 100]
    random.shuffle(chunks)
    progress = st.progress(0)
    status = st.empty()
    generated = []
    output_path = OUTPUT_DIR / "batch_generated_questions.jsonl"
    for index, source in enumerate(chunks, start=1):
        status.caption(f"Passage {index}/{len(chunks)}")
        questions, _ = generate_questions(client, model, source, PROMPT)
        accepted = questions[:target_count - len(generated)]
        if accepted:
            write_questions(output_path, accepted)
            generated.extend(accepted)
            st.session_state.generated_questions = generated
            st.session_state.questions_saved = True
            progress.progress(len(generated) / target_count)
        if len(generated) == target_count:
            break
    status.empty()
    if generated:
        st.success(f"Saved {len(generated)} questions to {output_path.name}.")
    if len(generated) < target_count:
        st.warning(f"Generated {len(generated)} of {target_count} requested questions.")


def render_single(client, model, dataset):
    left, right = st.columns(2)
    with left:
        st.subheader("Source passage")
        if st.button("Load random passage", disabled=not dataset):
            try:
                chunks = get_chunks(dataset)
                if chunks:
                    st.session_state.source_chunk = random.choice(chunks)
                else:
                    st.warning("This dataset has no passages.")
            except (OSError, ValueError) as error:
                st.error(f"Could not load passages: {error}")

        prompt = st.text_area("Prompt", PROMPT, height=240)
        source = st.session_state.source_chunk
        if source:
            st.text_area("Passage", source["text"], height=230, disabled=True)

    with right:
        st.subheader("Generated questions")
        if st.button("Generate", disabled=not source or not model):
            if "{{chunk}}" not in prompt:
                st.warning("Include {{chunk}} in the prompt.")
            else:
                try:
                    with st.spinner(f"Generating with {model}"):
                        questions, response = generate_questions(client, model, source, prompt)
                    if questions:
                        st.session_state.generated_questions = questions
                        st.session_state.questions_saved = False
                    else:
                        st.warning("Ollama returned no valid question-answer pairs.")
                        st.code(response)
                except Exception as error:
                    st.error(f"Generation failed: {error}")

        questions = st.session_state.generated_questions
        for index, question in enumerate(questions, start=1):
            st.markdown(f"**{index}. {question['question']}**")
            st.write(question["answer"])
            st.caption(str(question.get("level", "")))
            with st.expander(f"Passage for question {index}"):
                st.text(question.get("relevant_chunk", ""))

        if questions and st.button("Save questions", disabled=st.session_state.questions_saved):
            try:
                output_path = write_questions(OUTPUT_DIR / "generated_questions.jsonl", questions)
                st.session_state.questions_saved = True
                st.success(f"Saved to {output_path.name}.")
            except OSError as error:
                st.error(f"Could not save questions: {error}")


def main():
    st.set_page_config(page_title="ASAM Question Generator", layout="wide")
    st.title("ASAM Question Generator")

    st.session_state.setdefault("source_chunk", None)
    st.session_state.setdefault("generated_questions", [])
    st.session_state.setdefault("questions_saved", False)
    client = Client(host=OLLAMA_BASE_URL, timeout=OLLAMA_TIMEOUT)

    with st.sidebar:
        try:
            models = get_ollama_models(Client(host=OLLAMA_BASE_URL, timeout=5))
        except Exception as error:
            models = []
            st.warning(f"Could not list Ollama models: {error}")
        datasets = sorted(path.name for path in EMBEDDINGS_DIR.glob("asam_meta_*.jsonl"))
        model = st.selectbox("Ollama model", models)
        dataset = st.selectbox("Dataset", datasets)
        if not datasets:
            st.warning(f"No metadata files found in {EMBEDDINGS_DIR}.")
        count = st.number_input("Batch size", min_value=1, value=10, step=1)
        batch_requested = st.button("Generate batch", disabled=not model or not dataset)

    if batch_requested:
        try:
            run_batch(client, model, dataset, count)
        except Exception as error:
            st.error(f"Batch stopped: {error}")
    render_single(client, model, dataset)

    show_evaluation_interface()
    if st.session_state.get("show_eval_report"):
        show_evaluation_report()
        if st.button("Close evaluation report"):
            st.session_state.show_eval_report = False
            st.rerun()


if __name__ == "__main__":
    main()
