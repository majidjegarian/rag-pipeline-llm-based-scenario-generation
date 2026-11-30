import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from webui.components.chatbox import run_chat  # noqa: E402
from webui.components.comparison import run_comparison  # noqa: E402
from webui.components.diagram import show_retrieval_diagram  # noqa: E402
from webui.components.logs_viewer import show_logs  # noqa: E402
from webui.components.multi_retriever import show_multi_retriever_ui  # noqa: E402
from webui.components.sidebar import sidebar_options  # noqa: E402
from webui.config import PAGE_TITLE, SYSTEM_NAME  # noqa: E402
from webui.utils import validate_system  # noqa: E402


def main():
    st.set_page_config(page_title=PAGE_TITLE, layout="wide")
    st.title(SYSTEM_NAME)

    llm, retriever, data_source, topk, candidates, trace, alpha, scores = sidebar_options()

    ready, errors = validate_system(data_source)
    if not ready:
        with st.sidebar.expander("System status", expanded=True):
            for error in errors:
                st.markdown(error)

    if st.sidebar.checkbox("Show retrieval flow"):
        with st.sidebar.expander("Retrieval flow", expanded=True):
            show_retrieval_diagram()
    if st.sidebar.checkbox("Show system logs"):
        with st.sidebar.expander("System logs", expanded=True):
            show_logs()

    if llm == "compare_all":
        run_comparison(retriever, data_source, topk, candidates, alpha)
    elif llm == "compare_retrievers":
        show_multi_retriever_ui("ollama:mistral", data_source, topk, candidates, alpha)
    else:
        run_chat(llm, retriever, data_source, topk, candidates, trace, alpha, scores)


if __name__ == "__main__":
    main()
