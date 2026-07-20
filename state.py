from typing import Annotated, Sequence, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    current_intent: str
    db_action: str
    target_file: str
    retrieved_context: str
    db_operation_status: str
    pending_delete_file: str
    summary: str
    writing_requirement: str
    writing_context: str
    writing_outline: str
    writing_sections: list[str]
    writing_review: str
    writing_error: str
    writing_plan: str
    writing_evidence: str
    writing_stage: str
    plan_list: list[str]       # 动态任务清单（如 ["写引言", "写第一章"]）
    current_task: str          # 当前正在执行的任务
    past_steps: list[str]      # 已经完成的历史记录（防止大模型重复写）
    writing_sections: list[str] # 存放写好的一节节正文