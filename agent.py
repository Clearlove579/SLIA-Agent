import os
for k in [
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
]:
    os.environ.pop(k, None)
os.environ["HF_HUB_OFFLINE"] = "1"

from langgraph.graph import END, StateGraph

from memory import create_memory
from nodes import (
    agent_brain_node,
    evidence_assessor_node,
    executor_node,
    memory_summarize_node,
    merge_node,
    planner_node,
    review_node,
    route_after_assessor,
    route_after_solver,
    route_after_tool_executor,
    route_entry,
    should_continue,
    solver_node,
    tool_executor_node,
)
from state import AgentState

# ============================================
# 🔌 初始化 Skill 系统 — 自动发现并注册 skills/ 目录下的所有 skill
# ============================================
from skill_registry import skill_registry
_loaded_skills = skill_registry.auto_discover("./skills")
print(f"🧩 Skill 系统已初始化: {skill_registry.count} 个 skill 已就绪")
for s in _loaded_skills:
    print(f"   ✅ {s.name} v{s.version} — {s.description[:50]}")

workflow = StateGraph(AgentState)

# 注册所有核心节点
workflow.add_node("agent_brain", agent_brain_node)
workflow.add_node("planner_node", planner_node)
workflow.add_node("executor_node", executor_node)
workflow.add_node("tool_executor", tool_executor_node)
workflow.add_node("evidence_assessor_node", evidence_assessor_node)
workflow.add_node("solver_node", solver_node)
workflow.add_node("review_node", review_node)
workflow.add_node("merge_node", merge_node)
workflow.add_node("summarize", memory_summarize_node)

# ==========================================
# 1. 智能入口分发
# ==========================================
workflow.set_conditional_entry_point(
    route_entry,
    {
        "agent_brain": "agent_brain",
        "planner_node": "planner_node",
    },
)

# ==========================================
# 2. 快速短程回路 (日常查库问答/删改操作)
# ==========================================
workflow.add_conditional_edges(
    "agent_brain",
    should_continue,
    {
        "tool_executor": "tool_executor",
        "summarize": "summarize",
    },
)

# ==========================================
# 3. 深度长程回路 (长文规划与执行闭环)
# ==========================================
workflow.add_edge("planner_node", "executor_node")
workflow.add_edge("executor_node", "tool_executor")

workflow.add_conditional_edges(
    "tool_executor",
    route_after_tool_executor,
    {
        "agent_brain": "agent_brain",
        "evidence_assessor_node": "evidence_assessor_node",
        "solver_node": "solver_node",
    },
)

workflow.add_conditional_edges(
    "evidence_assessor_node",
    route_after_assessor,
    {
        "tool_executor": "tool_executor",
        "solver_node": "solver_node",
    },
)

# 🌟 魔法循环点：检查打勾清单决定下一步
workflow.add_conditional_edges(
    "solver_node",
    route_after_solver,
    {
        "executor_node": "executor_node", # 清单未空，折返回去干下一章
        "review_node": "review_node",     # 清单为空，提交给主编审查
    },
)

workflow.add_edge("review_node", "merge_node")
workflow.add_edge("merge_node", "summarize")

# ==========================================
# 4. 全局终点
# ==========================================
workflow.add_edge("summarize", END)

memory = create_memory()
app = workflow.compile(checkpointer=memory)