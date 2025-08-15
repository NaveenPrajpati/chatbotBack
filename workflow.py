from langgraph.graph import StateGraph, START, END
from nodes import (
    greeting_node,
    intent_analysis_node,
    processing_node,
    tool_execution_node,
    memory_update_node,
    route_conversation,
    human_review_check,
)
from state import ConversationState


def create_conversation_graph():
    """Create and return the conversation workflow graph"""

    workflow = StateGraph(ConversationState)

    # Add nodes
    workflow.add_node("greeting", greeting_node)
    workflow.add_node("intent_analysis", intent_analysis_node)
    workflow.add_node("processing", processing_node)
    workflow.add_node("tool_execution", tool_execution_node)
    workflow.add_node("memory_update", memory_update_node)

    # Define the flow
    workflow.add_edge(START, "greeting")

    # Add edges
    workflow.add_edge("greeting", "intent_analysis")

    # Conditional routing after intent analysis
    workflow.add_conditional_edges(
        "intent_analysis",
        route_conversation,
        {
            "processing": "processing",
            "tool_execution": "tool_execution",
            "complete": END,
        },
    )

    # Both processing and tool execution go to memory update
    workflow.add_edge("processing", "memory_update")
    workflow.add_edge("tool_execution", "memory_update")

    # Memory update can check for human review or end
    workflow.add_conditional_edges(
        "memory_update",
        human_review_check,
        {"human_review": END, "continue": END},  # In real app, route to human agent
    )

    return workflow.compile()


# Global graph instance
conversation_graph = create_conversation_graph()
