from redis.asyncio import Redis
import os
import json
from typing import Dict, Any, Optional, List
from datetime import datetime


class MemoryService:
    def __init__(self, redis_url: Optional[str] = None):
        # decode_responses=True -> str in/out (not bytes)
        url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self.redis: Redis = Redis.from_url(url, decode_responses=True)
        self.session_ttl = 86400  # 24 hours
        self.user_profile_ttl = 2592000  # 30 days

    def get_session_key(self, session_id: str) -> str:
        return f"session:{session_id}"

    def get_user_profile_key(self, user_id: str) -> str:
        return f"user_profile:{user_id}"

    async def save_conversation_state(
        self, session_id: str, state: Dict[str, Any]
    ) -> bool:
        try:
            key = self.get_session_key(session_id)
            serializable_state = self._serialize_state(state)
            await self.redis.setex(
                key, self.session_ttl, json.dumps(serializable_state)
            )
            return True
        except Exception as e:
            print(f"Error saving conversation state: {e}")
            return False

    async def load_conversation_state(
        self, session_id: str
    ) -> Optional[Dict[str, Any]]:
        try:
            key = self.get_session_key(session_id)
            state_json = await self.redis.get(key)
            if state_json:
                return self._deserialize_state(json.loads(state_json))
            return None
        except Exception as e:
            print(f"Error loading conversation state: {e}")
            return None

    async def save_user_profile(self, user_id: str, profile: Dict[str, Any]) -> bool:
        try:
            key = self.get_user_profile_key(user_id)
            profile["updated_at"] = datetime.now().isoformat()
            await self.redis.setex(key, self.user_profile_ttl, json.dumps(profile))
            return True
        except Exception as e:
            print(f"Error saving user profile: {e}")
            return False

    async def load_user_profile(self, user_id: str) -> Dict[str, Any]:
        try:
            key = self.get_user_profile_key(user_id)
            profile_json = await self.redis.get(key)
            if profile_json:
                return json.loads(profile_json)
            return self._create_default_profile(user_id)
        except Exception as e:
            print(f"Error loading user profile: {e}")
            return self._create_default_profile(user_id)

    def _serialize_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Convert LangChain messages to serializable format"""
        serialized = state.copy()

        if "messages" in serialized:
            serialized["messages"] = [
                {
                    "type": type(msg).__name__,
                    "content": msg.content,
                    "timestamp": datetime.now().isoformat(),
                }
                for msg in serialized["messages"]
            ]

        return serialized

    def _deserialize_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Convert serialized messages back to LangChain format"""
        from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

        if "messages" in state:
            messages = []
            for msg_data in state["messages"]:
                msg_type = msg_data["type"]
                content = msg_data["content"]

                if msg_type == "HumanMessage":
                    messages.append(HumanMessage(content=content))
                elif msg_type == "AIMessage":
                    messages.append(AIMessage(content=content))
                elif msg_type == "SystemMessage":
                    messages.append(SystemMessage(content=content))

            state["messages"] = messages

        return state

    def _create_default_profile(self, user_id: str) -> Dict[str, Any]:
        """Create default user profile"""
        return {
            "user_id": user_id,
            "preferences": {},
            "conversation_history": [],
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
        }


# Global memory service instance (uses REDIS_URL if provided)
memory_service = MemoryService()
