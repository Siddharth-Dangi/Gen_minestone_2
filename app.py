import streamlit as st
from agent import build_graph
from rag import create_vectorstore
import os

st.title("📊 AI Exam Question Analyzer")

# Create DB once
if not os.path.exists("db"):
    create_vectorstore()

graph = build_graph()

question = st.text_area("Enter your question")

if st.button("Analyze"):
    result = graph.invoke({"question": question})
    st.write(result["result"])