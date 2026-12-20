"""Minimal zero-vector-DB Persian RAG example using LangChain + IranRouter.

Run:
    export IRANROUTER_API_KEY="ir-..."
    export IRANROUTER_EMBED_MODEL="openai/text-embedding-3-small"
    python examples/rag_minimal.py
"""

from __future__ import annotations

import os

from langchain_core.prompts import ChatPromptTemplate

from langchain_iranrouter import (
    chunk_text,
    create_chat_model,
    create_embeddings,
    retrieve_top_k,
)

SAMPLE_PERSIAN_DOCS = """
ایران روتر (iranrouter.com) یک درگاه API سازگار با OpenAI و Anthropic است که دسترسی به بیش از ۵۷۰ مدل هوش مصنوعی را با یک کلید ir- و پرداخت ریالی فراهم می‌کند.
برای ابزارهایی که با پروتکل OpenAI کار می‌کنند مانند LangChain، نشانی پایه باید روی https://iranrouter.com/v1 تنظیم شود.
برای ابزارهایی مثل Claude Code، نشانی پایه روی https://iranrouter.com/anthropic و بدون /v1 قرار می‌گیرد.
اگر از کلید پلن رایگان استفاده می‌کنید، مدل‌های دارای پسوند :free مانند deepseek/deepseek-v4-flash:free در دسترس هستند.
اگر کیف پول خود را شارژ کرده‌اید (پرداخت به ازای مصرف)، پسوند :free را از شناسه مدل حذف کنید تا خطای 403 model_plan_only رخ ندهد.
"""


def main() -> None:
    embed_model = os.environ.get("IRANROUTER_EMBED_MODEL", "openai/text-embedding-3-small")
    question = "برای استفاده از LangChain با ایران روتر چه آدرس پایه‌ای لازم است؟"

    chunks = chunk_text(SAMPLE_PERSIAN_DOCS, chunk_size=220, overlap=40)
    embeddings = create_embeddings(model=embed_model)

    doc_vectors = embeddings.embed_documents(chunks)
    query_vector = embeddings.embed_query(question)
    top_hits = retrieve_top_k(query_vector, chunks, doc_vectors, k=2)

    context = "\n---\n".join(text for text, _score in top_hits)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "فقط بر اساس متن زمینه زیر به زبان فارسی پاسخ بده. اگر پاسخ در متن نبود، بگو در منابع نیست.",
            ),
            ("human", "زمینه:\n{context}\n\nسؤال: {question}"),
        ]
    )

    llm = create_chat_model(temperature=0.0, max_tokens=300)
    answer = (prompt | llm).invoke({"context": context, "question": question})

    print("پاسخ:")
    print(answer.content)
    print("\nبخش‌های بازیابی‌شده:")
    for idx, (text, score) in enumerate(top_hits, start=1):
        print(f"{idx}. (cosine={score:.3f}) {text[:90]}...")


if __name__ == "__main__":
    main()
