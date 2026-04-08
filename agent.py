from langgraph.graph import StateGraph
from rag import get_retriever
from model import get_llm

retriever = get_retriever()
llm = get_llm()

def analyze(state):
    question = state["question"]

    # simple rule-based difficulty (you can replace with ML later)
    difficulty = "Medium" if len(question) > 50 else "Easy"

    return {"question": question, "difficulty": difficulty}

def retrieve(state):
    docs = retriever.get_relevant_documents(state["question"])
    context = "\n".join([doc.page_content for doc in docs])
    return {"context": context, **state}

def generate(state):
    prompt = f"""
You are an educational expert.

Question: {state['question']}
Difficulty: {state['difficulty']}

Pedagogy Context:
{state['context']}

Give structured output:
- Analysis
- Learning Gaps
- Improvements
- Improved Question
- References
- Disclaimer
"""

    response = llm.generate_content(prompt)

    return {"result": response.text}

def build_graph():
    graph = StateGraph(dict)

    graph.add_node("analyze", analyze)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)

    graph.set_entry_point("analyze")
    graph.add_edge("analyze", "retrieve")
    graph.add_edge("retrieve", "generate")

    return graph.compile()