import streamlit as st


def show_chunk_viewer(metadata, used_indices):
    for index in used_indices:
        if 0 <= index < len(metadata):
            chunk = metadata[index]
            st.caption(chunk.get("id", f"Chunk {index}"))
            st.text(chunk["text"])
