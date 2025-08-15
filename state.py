from typing import List, Dict, Any, Annotated
from typing_extensions import NotRequired, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class ConversationState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    user_id: str
    session_id: str
    context: Dict[str, Any]
    user_profile: Dict[str, Any]
    current_step: NotRequired[str]
    tools_used: NotRequired[List[str]]
    conversation_summary: NotRequired[str]
    needs_human_review: NotRequired[bool]
