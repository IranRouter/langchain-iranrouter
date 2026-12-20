"""Structured JSON output example using Pydantic + LangChain + IranRouter.

Run:
    export IRANROUTER_API_KEY="ir-..."
    export IRANROUTER_MODEL="openai/gpt-4.1-mini"  # or any structured-output-capable model
    python examples/structured_output.py
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from langchain_iranrouter import create_chat_model


class SupportTicket(BaseModel):
    """Structured triage record extracted from a Persian user message."""

    category: str = Field(description="دسته‌بندی تیکت مثل billing یا api یا docs")
    priority: str = Field(description="اولویت: low, medium, high")
    summary: str = Field(description="خلاصه یک‌جمله‌ای به فارسی")


def main() -> None:
    llm = create_chat_model(temperature=0.0, max_tokens=300)
    structured_llm = llm.with_structured_output(SupportTicket)

    sample = "سلام، من حسابم رو شارژ کردم ولی موقع ارسال درخواست به deepseek:free خطای 403 می‌گیرم."
    ticket = structured_llm.invoke(sample)
    print(ticket.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
