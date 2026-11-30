import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import METRIC_LABELS  # noqa: E402
from evaluation.questions import load_questions_from_dir, read_questions  # noqa: E402
from evaluation_webui.visualizations import create_metrics_comparison_chart, create_radar_chart  # noqa: E402
from webui.config import DATA_SOURCE_OPTIONS, OLLAMA_OPTIONS, RETRIEVER_OPTIONS  # noqa: E402
from webui.utils import get_evaluator  # noqa: E402

GENERATED_DIR = PROJECT_ROOT / "question_webui" / "output"


def set_questions(questions):
    if not questions:
        st.warning("No questions found.")
        return
    st.session_state.questions = questions
    st.session_state.question_index = 0
    st.session_state.evaluation = None
    st.success(f"Loaded {len(questions)} questions.")


def load_questions():
    source = st.radio("Reference questions", ["Upload JSONL", "Generated questions"])
    try:
        if source == "Generated questions":
            if st.button("Load generated questions"):
                set_questions(load_questions_from_dir(GENERATED_DIR))
        else:
            uploaded = st.file_uploader("Question file", type="jsonl")
            if st.button("Load questions", disabled=uploaded is None):
                set_questions(read_questions(uploaded.getvalue().decode("utf-8-sig").splitlines()))
    except (OSError, ValueError) as error:
        st.error(f"Could not load questions: {error}")


def move_question(offset):
    st.session_state.question_index += offset


def choose_question(questions):
    left, middle, right = st.columns([1, 4, 1])
    with middle:
        st.selectbox(
            "Question",
            range(len(questions)),
            format_func=lambda idx: f"{idx + 1}. {questions[idx]['question'][:75]}",
            key="question_index",
        )
    index = st.session_state.question_index
    left.button("Previous", on_click=move_question, args=(-1,), disabled=index == 0)
    right.button("Next", on_click=move_question, args=(1,), disabled=index == len(questions) - 1)
    return index


def render_results(results, question_index):
    successes = [result for result in results if result["success"]]
    for result in results:
        if not result["success"]:
            st.error(f"{result['retriever']}: {result['error']}")

    if successes:
        frame = pd.DataFrame([
            {"Retriever": row["retriever"], **{label: row["metrics"][key] for label, key in METRIC_LABELS.items()}}
            for row in successes
        ])
        st.subheader("Evaluation results")
        columns = {label: st.column_config.NumberColumn(format="percent") for label in METRIC_LABELS}
        st.dataframe(frame, column_config=columns, hide_index=True)

        bars, radar, answers = st.tabs(["Bar charts", "Radar chart", "Answers and passages"])
        with bars:
            st.plotly_chart(create_metrics_comparison_chart(frame))
        with radar:
            st.plotly_chart(create_radar_chart(frame))
        with answers:
            for row in successes:
                with st.expander(row["retriever"]):
                    st.write(row["answer"])
                    for passage, score in zip(row["chunks"], row["faiss_scores"]):
                        st.caption(f"FAISS score {score:.3f}")
                        st.text(passage)

        st.download_button(
            "Download CSV",
            frame.to_csv(index=False),
            file_name=f"evaluation_q{question_index + 1}.csv",
            mime="text/csv",
        )
    st.download_button(
        "Download JSON",
        json.dumps(results, indent=2, ensure_ascii=False),
        file_name=f"evaluation_q{question_index + 1}.json",
        mime="application/json",
    )


def main():
    st.set_page_config(page_title="ASAM RAG Evaluation", layout="wide")
    st.title("ASAM RAG Evaluation")
    st.session_state.setdefault("questions", [])
    st.session_state.setdefault("question_index", 0)
    st.session_state.setdefault("evaluation", None)

    with st.sidebar:
        load_questions()
        st.divider()
        retrievers = st.multiselect(
            "Retrievers",
            list(RETRIEVER_OPTIONS.values()),
            default=["mmr05", "vrsd"],
            format_func={value: label for label, value in RETRIEVER_OPTIONS.items()}.__getitem__,
        )
        model = OLLAMA_OPTIONS[st.selectbox("Answer model", list(OLLAMA_OPTIONS))]
        dataset = DATA_SOURCE_OPTIONS[st.selectbox("Chunk set", list(DATA_SOURCE_OPTIONS))]
        with st.expander("Retrieval settings"):
            topk = st.slider("Top K", 1, 10, 5)
            faiss_topn = st.slider("FAISS candidates", 10, 50, 20)
            alpha = st.slider("VRSD alpha", 0.0, 1.0, 0.2, 0.1)

    questions = st.session_state.questions
    if not questions:
        st.info("Load reference questions from the sidebar. A sample file is in data/questions/.")
        return

    index = choose_question(questions)
    question = questions[index]
    st.subheader("Reference answer")
    st.write(question["answer"])
    source = question["relevant_chunk"]
    if source:
        with st.expander("Reference passage"):
            st.text(source)
    else:
        st.caption("This question has no reference passage.")

    # Results are only shown for the settings they were computed with.
    run_key = (index, tuple(retrievers), model, dataset, topk, faiss_topn, alpha)
    if st.button("Run evaluation", type="primary", disabled=not retrievers):
        st.session_state.evaluation = None
        try:
            with st.spinner("Evaluating"):
                evaluator = get_evaluator(dataset, model, topk, faiss_topn, alpha)
                results = evaluator.evaluate_all_retrievers(
                    question["question"], question["answer"], source, retrievers
                )
            st.session_state.evaluation = (run_key, results)
        except Exception as error:
            st.error(f"Evaluation failed: {error}")

    saved = st.session_state.evaluation
    if saved and saved[0] == run_key:
        render_results(saved[1], index)


if __name__ == "__main__":
    main()
