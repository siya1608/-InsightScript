from langchain_core.runnables import RunnableLambda
from core.vector_store import build_vector_store, load_vector_store, get_retriever
from core.llm import invoke_llm


def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])


def _make_rag_runnable(retriever):
    def answer_fn(question: str) -> str:
        docs = retriever.invoke(question)
        context = format_docs(docs)
        system_prompt = (
            "You are an expert meeting assistant. Answer the user's question "
            "based ONLY on the meeting transcript context provided below.\n\n"
            "If the answer is not found in the context, say:\n"
            '"I could not find this information in the meeting transcript."\n\n'
            "Always be concise and precise. If quoting someone, mention it clearly.\n\n"
            f"Context from meeting transcript:\n{context}"
        )
        return invoke_llm(system_prompt, question, temperature=0.3)

    return RunnableLambda(answer_fn)


def build_rag_chain(transcript: str):
    vector_store = build_vector_store(transcript)
    retriever = get_retriever(vector_store, k=4)
    return _make_rag_runnable(retriever)


def load_rag_chain():
    vector_store = load_vector_store()
    retriever = get_retriever(vector_store, k=4)
    return _make_rag_runnable(retriever)


def ask_question(rag_chain, question: str) -> str:
    print(f"Question: {question}")
    answer = rag_chain.invoke(question)
    print(f"Answer: {answer}")
    return answer
