"""Bounded tool-calling example using LangChain @tool + IranRouter.

Run:
    export IRANROUTER_API_KEY="ir-..."
    export IRANROUTER_MODEL="openai/gpt-4.1-mini"  # or any tool-capable model on your plan
    python examples/tool_calling.py
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

from langchain_iranrouter import create_chat_model

MAX_TOOL_ROUNDS = 4


@tool
def rial_to_toman(amount_rial: int) -> str:
    """Convert an integer Iranian Rial amount to Toman."""
    if amount_rial < 0:
        return "مبلغ باید نامنفی باشد."
    toman = amount_rial // 10
    return f"{toman:,} تومان"


@tool
def estimate_tokens(text: str) -> str:
    """Roughly estimate token count for a short string (illustrative heuristic)."""
    words = len(text.split())
    return f"تقریباً {max(1, round(words * 1.4))} توکن (تخمین تقریبی)"


def main() -> None:
    tools = [rial_to_toman, estimate_tokens]
    tool_map = {t.name: t for t in tools}

    llm = create_chat_model(temperature=0.0, max_tokens=400).bind_tools(tools)
    messages: list[object] = [
        HumanMessage(content="مبلغ 2500000 ریال چند تومان است؟ از ابزار مناسب استفاده کن.")
    ]

    for _ in range(MAX_TOOL_ROUNDS):
        ai_msg = llm.invoke(messages)
        messages.append(ai_msg)
        if not ai_msg.tool_calls:
            print(ai_msg.content)
            return

        for call in ai_msg.tool_calls:
            fn = tool_map.get(call["name"])
            if fn is None:
                result = f"ابزار ناشناخته: {call['name']}"
            else:
                result = str(fn.invoke(call["args"]))
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

    raise RuntimeError(f"Tool loop exceeded MAX_TOOL_ROUNDS={MAX_TOOL_ROUNDS}.")


if __name__ == "__main__":
    main()
