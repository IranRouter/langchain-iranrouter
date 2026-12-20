"""Streaming LCEL chain example using LangChain + IranRouter.

Run:
    export IRANROUTER_API_KEY="ir-..."
    python examples/streaming_and_lcel.py
"""

from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from langchain_iranrouter import create_chat_model


def main() -> None:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "تو یک دستیار مهندسی نرم‌افزار هستی. پاسخ‌ها را کوتاه، دقیق و به فارسی بنویس."),
            ("human", "موضوع: {topic}\nیک توضیح کاربردی در ۳ مورد ارائه بده."),
        ]
    )
    llm = create_chat_model(temperature=0.2, max_tokens=400, streaming=True)
    chain = prompt | llm | StrOutputParser()

    for chunk in chain.stream({"topic": "معماری میکروسرویس"}):
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
