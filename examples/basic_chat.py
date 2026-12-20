"""Minimal chat completion example using LangChain + IranRouter.

Run:
    export IRANROUTER_API_KEY="ir-..."
    python examples/basic_chat.py
"""

from __future__ import annotations

from langchain_iranrouter import create_chat_model


def main() -> None:
    llm = create_chat_model(
        # Free plan default: deepseek/deepseek-v4-flash:free
        # Pay-as-you-go keys: drop ':free' (e.g. deepseek/deepseek-v4-flash)
        temperature=0.3,
        max_tokens=300,
    )
    response = llm.invoke("در دو جمله کوتاه بگو ایران روتر چه کمکی به توسعه‌دهندگان ایرانی می‌کند؟")
    print(response.content)


if __name__ == "__main__":
    main()
