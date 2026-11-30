import streamlit as st

from llm.factory import OLLAMA_MODELS, create_llm
from llm.prompt_builder import build_prompt
from webui.logger import logger
from webui.utils import get_rag_engine


def run_comparison(retriever, data_source, topk, faiss_topn, vrsd_alpha=0.2):
    """Answer one question with every model using the same retrieved context."""
    st.subheader("Compare language models")
    question = st.text_input("Question", placeholder="What is OpenSCENARIO?")
    if not st.button("Compare models", type="primary"):
        return
    question = question.strip()
    if not question:
        st.warning("Enter a question.")
        return

    try:
        with st.spinner("Retrieving context..."):
            rag = get_rag_engine("ollama:mistral", retriever, data_source, topk, faiss_topn, vrsd_alpha)
            indices = rag.retrieve(question)
    except Exception as error:
        logger.error(f"Retrieval failed: {error}")
        st.error(f"Retrieval failed: {error}")
        return

    if not indices:
        st.info("No relevant chunks found.")
        return

    chunks = [rag.metadata[index]["text"] for index in indices]
    with st.expander(f"Shared context ({len(chunks)} chunks)"):
        for index, chunk in zip(indices, chunks):
            st.caption(f"Chunk {index}")
            st.text(chunk)

    prompt = build_prompt(question, chunks)
    for model in OLLAMA_MODELS:
        with st.container(border=True):
            st.subheader(model.capitalize())
            try:
                with st.spinner(f"Generating with {model}..."):
                    answer = create_llm(model).generate(prompt)
                st.markdown(answer)
            except Exception as error:
                logger.error(f"{model} generation failed: {error}")
                st.error(f"Generation failed: {error}")
