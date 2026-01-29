import streamlit as st
from datetime import datetime
from rag_system import (
    clear_faiss_index,
)


def create_document_id():
    return datetime.now().strftime("%Y%m%d%H%M%S%f")


def get_active_chat_history():
    if st.session_state.active_document_id is None:
        return []
    doc = st.session_state.documents.get(st.session_state.active_document_id, {})
    return doc["chat_history"] if doc else []


def add_to_chat_history(question, answer, sources):
    if st.session_state.active_document_id is None:
        return
    doc = st.session_state.documents.get(st.session_state.active_document_id, {})
    if doc:
        doc["chat_history"].append(
            {
                "question": question,
                "answer": answer,
                "sources": sources,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        )


def reset_system():
    clear_faiss_index()
    st.session_state.documents = {}
    st.session_state.active_document_id = None
    st.session_state.index_loaded = False
    st.session_state.vectorstore = None
    st.session_state.reset_counter += 1
