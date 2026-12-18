import os
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from sarvamai import SarvamAI


def _invoke_sarvam(system_prompt: str, user_text: str, temperature: float = 0.3) -> str:
    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise ValueError(
            "Neither a working MISTRAL_API_KEY nor SARVAM_API_KEY is available."
        )
    client = SarvamAI(api_subscription_key=api_key)
    response = client.chat.completions(
        model=os.getenv("SARVAM_CHAT_MODEL", "sarvam-105b"),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        temperature=temperature,
    )
    return (response.choices[0].message.content or "").strip()


def _invoke_mistral(system_prompt: str, user_text: str, temperature: float = 0.3) -> str:
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY is not set.")
    llm = ChatMistralAI(
        model="mistral-small-latest",
        mistral_api_key=api_key,
        temperature=temperature,
    )
    prompt = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("human", "{text}")]
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"text": user_text})


def invoke_llm(system_prompt: str, user_text: str, temperature: float = 0.3) -> str:
    """Invoke configured LLM (auto-falls back from Mistral to Sarvam AI if Mistral fails)."""
    provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()

    if provider == "sarvam":
        return _invoke_sarvam(system_prompt, user_text, temperature)

    if provider == "mistral":
        return _invoke_mistral(system_prompt, user_text, temperature)

    # Auto mode: try Mistral if key exists, fall back to Sarvam on any API/billing error
    if os.getenv("MISTRAL_API_KEY"):
        try:
            return _invoke_mistral(system_prompt, user_text, temperature)
        except Exception as mistral_err:
            if os.getenv("SARVAM_API_KEY"):
                print(f"Mistral unavailable ({mistral_err}); falling back to Sarvam AI.")
                return _invoke_sarvam(system_prompt, user_text, temperature)
            raise

    if os.getenv("SARVAM_API_KEY"):
        return _invoke_sarvam(system_prompt, user_text, temperature)

    raise ValueError(
        "No API key configured. Add MISTRAL_API_KEY or SARVAM_API_KEY in Settings or .env."
    )
