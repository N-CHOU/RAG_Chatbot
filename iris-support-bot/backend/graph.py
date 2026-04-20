"""
graph.py — compiles the LangGraph state machine.

Import `app` from here to invoke the chatbot:
    from backend.graph import app
    result = app.invoke(state)
"""
from langgraph.graph import StateGraph, END

from backend.agents import (
    AgentState,
    router_node,
    support_node,
    esg_node,
    ticket_node,
    general_node,
)


def _post_support_router(state: dict) -> str:
    """After support_node: hand off to ticket_node if subcategory was just collected."""
    if state.get("next_node") == "ticket":
        return "ticket"
    return END


workflow = StateGraph(AgentState)
workflow.add_node("router",  router_node)
workflow.add_node("support", support_node)
workflow.add_node("esg",     esg_node)
workflow.add_node("ticket",  ticket_node)
workflow.add_node("general", general_node)

workflow.set_entry_point("router")

workflow.add_conditional_edges("router",  lambda s: s["next_node"])
workflow.add_conditional_edges("support", _post_support_router)
workflow.add_edge("esg",     END)
workflow.add_edge("ticket",  END)
workflow.add_edge("general", END)

app = workflow.compile()
