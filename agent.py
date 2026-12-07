import os
import requests
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

load_dotenv()

RATES_URL = "https://open.er-api.com/v6/latest/USD"

# Common names -> currency codes (so "rupees" and "dollars" work)
NAME_TO_CODE = {
    "dollar": "USD", "dollars": "USD", "us dollar": "USD", "us dollars": "USD",
    "rupee": "INR", "rupees": "INR", "indian rupee": "INR", "indian rupees": "INR",
    "euro": "EUR", "euros": "EUR",
    "yen": "JPY", "japanese yen": "JPY",
    "pound": "GBP", "pounds": "GBP", "british pound": "GBP",
    "yuan": "CNY", "renminbi": "CNY",
    "franc": "CHF", "swiss franc": "CHF",
    "canadian dollar": "CAD", "canadian dollars": "CAD",
    "australian dollar": "AUD", "australian dollars": "AUD",
    "dirham": "AED", "dirhams": "AED",
    "won": "KRW", "peso": "MXN", "pesos": "MXN",
}


def to_code(text: str) -> str:
    t = text.strip().lower()
    return NAME_TO_CODE.get(t, t.upper())


@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert an amount from one currency to another at today's live rate.
    Accepts 3-letter codes (USD, INR) or names (dollars, rupees)."""
    try:
        if amount < 0:
            return "Error: the amount cannot be negative."

        src, dst = to_code(from_currency), to_code(to_currency)

        response = requests.get(RATES_URL, timeout=10)
        response.raise_for_status()
        data = response.json()

        if data.get("result") != "success":
            return "Error: the exchange-rate service returned a problem. Please try again later."

        rates = data["rates"]
        for code in (src, dst):
            if code not in rates:
                return f"Error: the currency '{code}' is not supported."

        # The math is done here in code, not by the AI
        rate = rates[dst] / rates[src]
        converted = amount * rate
        rate_date = data.get("time_last_update_utc", "unknown")

        return (
            f"{amount:,.2f} {src} = {converted:,.2f} {dst}\n"
            f"Rate: 1 {src} = {rate:.4f} {dst}\n"
            f"Rate date: {rate_date}"
        )
    except requests.exceptions.RequestException:
        return "Error: could not reach the exchange-rate service. Please check your internet and try again."
    except Exception:
        return "Error: something went wrong while converting. Please try again."


SYSTEM_PROMPT = (
    "You are a currency converter assistant. "
    "For any request to convert money between two currencies, call the convert_currency tool. "
    "Turn currency names into codes if you can (rupees = INR, euros = EUR). "
    "If the amount or a currency is missing, ask the user for it in one short sentence. "
    "If the request is about anything else (historical rates, crypto, financial advice, "
    "or other topics), reply exactly: I can't help with that."
)

_agent = None


def get_agent():
    global _agent
    if _agent is None:
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise RuntimeError("LLM_API_KEY is missing. Add it to your .env file.")
        llm = ChatOpenAI(
            model=os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"),
            api_key=api_key,
            base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
            temperature=0,
        )
        _agent = create_agent(model=llm, tools=[convert_currency], system_prompt=SYSTEM_PROMPT)
    return _agent


def ask(question: str) -> str:
    result = get_agent().invoke({"messages": [{"role": "user", "content": question}]})
    messages = result["messages"]

    # If the tool ran, show ITS output so the numbers come from code, not the AI
    for m in reversed(messages):
        if m.type == "tool":
            return m.content

    # Otherwise show the AI's reply (e.g. "I can't help with that.")
    content = messages[-1].content
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content