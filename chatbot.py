from typing import Dict, Any
from langchain_core.messages import HumanMessage
from workflow import conversation_graph
from state import ConversationState
from memory import memory_service
import uuid
from datetime import datetime


class ChatbotService:
    def __init__(self):
        self.graph = conversation_graph
        self.memory = memory_service

    async def process_message(
        self,
        message: str,
        session_id: str,
        user_id: str = None,
        context: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """Process user message and return AI response"""

        # Load existing conversation state or create new
        state = await self._get_or_create_state(session_id, user_id, context or {})

        # Add user message to state
        user_message = HumanMessage(content=message)
        state["messages"].append(user_message)

        try:
            # Process through LangGraph
            result = await self.graph.ainvoke(state)

            # Save updated state
            await self.memory.save_conversation_state(session_id, result)

            # Save user profile if updated
            if user_id and result.get("user_profile"):
                await self.memory.save_user_profile(user_id, result["user_profile"])

            # Extract AI response
            ai_response = ""
            if result["messages"]:
                last_message = result["messages"][-1]
                if hasattr(last_message, "content"):
                    ai_response = last_message.content

            return {
                "response": ai_response,
                "session_id": session_id,
                "conversation_state": {
                    "current_step": result.get("current_step"),
                    "tools_used": result.get("tools_used", []),
                    "needs_human_review": result.get("needs_human_review", False),
                },
                "suggested_actions": self._generate_suggested_actions(result),
            }

        except Exception as e:
            print(f"Error processing message: {e}")
            return {
                "response": "I'm sorry, I encountered an error. Please try again.",
                "session_id": session_id,
                "error": str(e),
            }

    async def _get_or_create_state(
        self, session_id: str, user_id: str, context: Dict[str, Any]
    ) -> ConversationState:
        """Get existing conversation state or create new one"""

        # Try to load existing state
        existing_state = await self.memory.load_conversation_state(session_id)

        if existing_state:
            return existing_state

        # Create new state
        user_profile = {}
        if user_id:
            user_profile = await self.memory.load_user_profile(user_id)

        return ConversationState(
            messages=[],
            user_id=user_id or str(uuid.uuid4()),
            session_id=session_id,
            context=context,
            user_profile=user_profile,
            current_step="greeting",
            tools_used=[],
            conversation_summary="",
            needs_human_review=False,
        )

    def _generate_suggested_actions(self, state: ConversationState) -> list:
        """Generate suggested actions based on conversation state"""

        suggestions = []
        intent = state["context"].get("intent")

        if intent == "question":
            suggestions.extend(
                [
                    "Ask a follow-up question",
                    "Request more details",
                    "Search for related information",
                ]
            )
        elif intent == "task":
            suggestions.extend(
                ["Break down the task", "Set reminders", "Get step-by-step guidance"]
            )

        return suggestions[:3]  # Limit to 3 suggestions


# Global chatbot service instance
chatbot_service = ChatbotService()
