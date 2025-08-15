from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from state import ConversationState
import json
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3, max_tokens=1000)

# Initialize tools
wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())


def greeting_node(state: ConversationState) -> dict:
    """Emit a greeting only when the thread has no messages yet."""

    updates: dict = {"current_step": "processing"}

    if len(state.get("messages", [])) == 0:
        updates["messages"] = [
            AIMessage(content="Hello! I'm your AI assistant. How can I help you today?")
        ]
        updates["conversation_summary"] = "Conversation initiated with greeting"

    return updates


def intent_analysis_node(state: ConversationState) -> ConversationState:
    """Analyze user intent and determine conversation path"""

    last_message = state["messages"][-1]
    if isinstance(last_message, HumanMessage):

        # Intent analysis prompt
        intent_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are an intent classifier. Classify the user's message into one of these categories:
            - greeting: General greetings and pleasantries
            - question: Information seeking questions
            - task: Requests for specific tasks or actions
            - complex: Multi-step or complex requests
            - casual: Casual conversation
            
            Respond with only the category name.""",
                ),
                ("user", "{message}"),
            ]
        )

        intent_chain = intent_prompt | llm
        intent_result = intent_chain.invoke({"message": last_message.content})
        intent = intent_result.content.strip().lower()

        return {
            **state,
            "context": {**state["context"], "intent": intent},
            "current_step": "processing",
        }

    return state


def processing_node(state: ConversationState) -> ConversationState:
    """Main processing node for generating responses"""

    last_message = state["messages"][-1]
    if not isinstance(last_message, HumanMessage):
        return state

    # Build context for the prompt
    conversation_context = {
        "user_profile": state.get("user_profile", {}),
        "conversation_summary": state.get("conversation_summary", ""),
        "intent": state["context"].get("intent", "general"),
        "session_id": state["session_id"],
    }

    # Main conversation prompt
    conversation_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a helpful AI assistant. Use the following context to provide relevant responses:
        
        User Profile: {user_profile}
        Conversation Summary: {conversation_summary}
        Detected Intent: {intent}
        Session ID: {session_id}
        
        Provide helpful, contextual responses. If you need additional information, ask clarifying questions.
        If the user's request requires external information, indicate that you can help research it.""",
            ),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )

    # Get recent messages for context (last 10)
    recent_messages = state["messages"][-10:]

    chain = conversation_prompt | llm
    response = chain.invoke({"messages": recent_messages, **conversation_context})

    ai_message = AIMessage(content=response.content)

    return {
        **state,
        "messages": state["messages"] + [ai_message],
        "current_step": "memory_update",
    }


def tool_execution_node(state: ConversationState) -> ConversationState:
    """Execute tools based on user request"""

    last_human_message = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            last_human_message = msg
            break

    if not last_human_message:
        return state

    message_content = last_human_message.content.lower()

    # Simple tool routing logic
    if any(
        keyword in message_content
        for keyword in ["search", "wikipedia", "look up", "find information"]
    ):
        try:
            # Extract search query (simplified)
            query = (
                last_human_message.content.replace("search", "")
                .replace("wikipedia", "")
                .strip()
            )
            if len(query) > 3:
                result = wikipedia.run(query)

                tool_response = AIMessage(
                    content=f"Here's what I found:\n\n{result[:500]}..."
                )

                return {
                    **state,
                    "messages": state["messages"] + [tool_response],
                    "tools_used": state.get("tools_used", []) + ["wikipedia"],
                    "current_step": "memory_update",
                }
        except Exception as e:
            error_response = AIMessage(
                content="I encountered an error while searching. Let me help you in another way."
            )
            return {
                **state,
                "messages": state["messages"] + [error_response],
                "current_step": "memory_update",
            }

    # If no tool needed, continue to regular processing
    return {**state, "current_step": "processing"}


def memory_update_node(state: ConversationState) -> ConversationState:
    """Update conversation memory and user profile"""

    # Update conversation summary
    if len(state["messages"]) > 2:
        summary_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Summarize this conversation in 2-3 sentences, focusing on key topics and user preferences.",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        summary_chain = summary_prompt | llm
        summary_result = summary_chain.invoke({"messages": state["messages"][-6:]})

        updated_summary = summary_result.content
    else:
        updated_summary = state.get("conversation_summary", "")

    # Extract user preferences (simplified)
    user_profile = state.get("user_profile", {})
    last_human_msg = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            last_human_msg = msg
            break

    if last_human_msg:
        # Simple preference extraction
        content = last_human_msg.content.lower()
        if "i like" in content or "i prefer" in content:
            user_profile["preferences"] = user_profile.get("preferences", {})
            user_profile["preferences"]["last_expressed"] = last_human_msg.content
            user_profile["updated_at"] = datetime.now().isoformat()

    return {
        **state,
        "conversation_summary": updated_summary,
        "user_profile": user_profile,
        "current_step": "complete",
    }


def route_conversation(state: ConversationState) -> str:
    """Route conversation based on current state and context"""

    intent = state["context"].get("intent", "general")
    last_message = state["messages"][-1] if state["messages"] else None

    if not isinstance(last_message, HumanMessage):
        return "complete"

    message_content = last_message.content.lower()

    # Tool routing
    if any(
        keyword in message_content
        for keyword in ["search", "wikipedia", "look up", "find information"]
    ):
        return "tool_execution"

    # Complex query routing
    if intent == "complex" or len(message_content) > 200:
        return "processing"

    # Default processing
    return "processing"


def human_review_check(state: ConversationState) -> str:
    """Check if human review is needed"""

    # Simple logic - can be enhanced with ML classification
    last_message = state["messages"][-1] if state["messages"] else None

    if isinstance(last_message, HumanMessage):
        content = last_message.content.lower()
        sensitive_topics = [
            "medical",
            "legal",
            "financial advice",
            "emergency",
            "crisis",
        ]

        if any(topic in content for topic in sensitive_topics):
            return "human_review"

    return "continue"
