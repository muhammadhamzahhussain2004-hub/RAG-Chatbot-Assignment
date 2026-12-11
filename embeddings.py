import streamlit as st
from sentence_transformers import SentenceTransformer
from .config import EMBEDDING_MODEL

@st.cache_resource(show_spinner="Loading embedding model (first run may take a little while)...")
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)
