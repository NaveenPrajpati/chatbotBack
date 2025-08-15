from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from fastapi import APIRouter, HTTPException, BackgroundTasks
from models import ChatRequest, ChatResponse
from chatbot import chatbot_service
import uuid
from memory import memory_service
from datetime import datetime

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/message", response_model=ChatResponse)
async def send_message(request: ChatRequest, background_tasks: BackgroundTasks):
    """Send message to chatbot and get response"""
    try:
        # Generate session ID if not provided
        if not request.session_id:
            request.session_id = str(uuid.uuid4())

        # Process message
        result = await chatbot_service.process_message(
            message=request.message,
            session_id=request.session_id,
            user_id=request.user_id,
            context=request.context,
        )

        return ChatResponse(
            message=result["response"],
            session_id=result["session_id"],
            conversation_state=result.get("conversation_state", {}),
            suggested_actions=result.get("suggested_actions", []),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/history/{session_id}")
async def get_conversation_history(session_id: str):
    """Get conversation history for a session"""

    try:

        state = await memory_service.load_conversation_state(session_id)

        if not state:
            raise HTTPException(status_code=404, detail="Session not found")

        # Convert messages to API format
        messages = []
        for msg in state.get("messages", []):
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            messages.append(
                {
                    "role": role,
                    "content": msg.content,
                    "timestamp": getattr(msg, "timestamp", None),
                }
            )
        data = {
            "session_id": session_id,
            "messages": messages,
            "conversation_summary": state.get("conversation_summary", ""),
        }
        return data

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/session/{session_id}")
async def clear_conversation(session_id: str):
    """Clear conversation history"""

    try:

        key = memory_service.get_session_key(session_id)
        await memory_service.redis.delete(key)

        return {"message": "Conversation cleared successfully"}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
