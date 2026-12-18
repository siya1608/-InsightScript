from langchain_text_splitters import RecursiveCharacterTextSplitter
from core.llm import invoke_llm


def split_transcript(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200,
    )
    return splitter.split_text(transcript)


def summarize(transcript: str) -> str:
    chunks = split_transcript(transcript)
    if not chunks:
        return "No transcript content to summarize."

    if len(chunks) == 1:
        return invoke_llm(
            "You are an expert meeting summarizer. Summarize this meeting transcript "
            "into clear, concise, professional bullet points.",
            chunks[0],
            temperature=0.3,
        )

    chunk_summaries = [
        invoke_llm(
            "Summarize this portion of a meeting transcript concisely.",
            chunk,
            temperature=0.3,
        )
        for chunk in chunks
    ]
    combined = "\n\n".join(chunk_summaries)
    return invoke_llm(
        "You are an expert meeting summarizer. Combine these partial summaries "
        "into one final professional meeting summary in bullet points.",
        combined,
        temperature=0.3,
    )


def generate_title(transcript: str) -> str:
    return invoke_llm(
        "Based on the meeting transcript, generate a short professional meeting title "
        "(max 8 words). Only return the title, nothing else.",
        transcript[:2000],
        temperature=0.3,
    )
