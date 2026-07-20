import json
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

from state import AgentState
from tools import get_all_tools, get_tool_by_name, get_tools_description

llm = ChatOpenAI(
    model="qwen2.5:7b",
    temperature=0,
    base_url="http://172.25.176.1:11434/v1",
    api_key="ollama",
)


def _make_agent_llm():
    """动态创建 agent_llm，每次调用时使用最新的工具列表。

    这样新注册的 skill 可以立即被 Agent 使用，无需重启。
    """
    return llm.bind_tools(get_all_tools())


# 向后兼容：模块加载时创建初始绑定
agent_llm = _make_agent_llm()

# ==========================================
# 工具函数 (保持原样)
# ==========================================
def _latest_user_content(state: AgentState) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""

def _is_long_writing_request(text: str) -> bool:
    writing_keywords = ["综述", "长文", "论文", "review", "survey", "introduction", "related work", "背景", "引言", "撰写", "写一篇", "写文章"]
    normalized = text.lower()
    return any(keyword.lower() in normalized for keyword in writing_keywords)

def route_entry(state: AgentState):
    if _is_long_writing_request(_latest_user_content(state)):
        return "planner_node"
    return "agent_brain"

def _latest_ai_message(state: AgentState) -> AIMessage | None:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, AIMessage):
            return message
    return None

def _has_tool_calls(message: AIMessage | None) -> bool:
    return bool(message and getattr(message, "tool_calls", None))

def _is_delete_confirmation(text: str) -> bool:
    normalized = text.strip().lower()
    confirmations = ["是", "确认", "删", "删除", "删吧", "可以", "同意", "yes", "y", "confirm", "delete"]
    cancellations = ["不", "否", "取消", "算了", "不要", "no", "cancel"]
    return any(word in normalized for word in confirmations) and not any(word in normalized for word in cancellations)

def _serialize_tool_result(result: Any) -> str:
    if isinstance(result, str):
        return result
    return json.dumps(result, ensure_ascii=False)

def _recent_tool_evidence(state: AgentState) -> str:
    chunks = []
    for message in state.get("messages", []):
        if isinstance(message, ToolMessage):
            name = getattr(message, "name", "") or "tool"
            chunks.append(f"[{name}]\n{message.content}")
    return "\n\n".join(chunks)

# ==========================================
# 日常问答与路由控制节点
# ==========================================
def agent_brain_node(state: AgentState):
    """Cognitive center: decide whether to answer directly or request real tool calls."""
    print("\n🧠 [Agent Brain] 正在基于上下文自主决定回答或调用工具...")
    summary = state.get("summary", "")
    pending_file = state.get("pending_delete_file", "")

    memory_block = f"\n\n【长期记忆摘要】\n{summary}\n" if summary else ""
    pending_block = (
        f"\n\n【待确认删除任务】\n当前等待用户确认删除文件：{pending_file}\n如果用户明确确认删除，请调用 delete_from_db(filename=该文件名)。如果用户取消，请直接回复已取消。"
        if pending_file else "\n\n【待确认删除任务】\n当前没有待确认删除任务。删除文献前必须先列出/确认目标文件，并向用户请求确认。"
    )

    # 动态生成工具描述（包含新注册的 skill）
    tools_desc = get_tools_description()

    system_prompt = SystemMessage(
        content=(
            "你是一个基于 Tool Calling 的科研文献写作助手，不再做固定 Router 分类。\n"
            "你需要自己判断下一步：要么直接生成自然语言回复，要么调用一个或多个工具。\n\n"
            "可用工具：\n"
            f"{tools_desc}\n\n"
            "行为规则：\n"
            "1. 文献问答时，先自行把用户问题改写成适合检索的英文关键词，再调用 retrieve_papers；拿到 ToolMessage 后，用中文严谨回答，并标注引用来源。\n"
            "2. 写综述/长文必须使用 Plan-Solve 范式。\n"
            "3. 入库、删库、列库必须通过工具完成。\n"
            "4. 删除文献必须保守：若用户只是提出删除请求，优先调用 list_papers 或向用户确认；只有用户确认后才能调用 delete_from_db。\n"
            "5. 与科研文献无关的闲聊，简短说明你专注于科研文献问答、写作和知识库管理。\n"
            "6. 如果工具返回错误或检索不到内容，如实说明，不要编造。\n"
            f"{memory_block}{pending_block}"
        )
    )

    response = _make_agent_llm().invoke([system_prompt] + list(state.get("messages", [])))
    update = {"messages": [response]}

    if not _has_tool_calls(response):
        content = str(response.content or "").strip()
        if content:
            update["retrieved_context"] = content
            if pending_file and any(word in _latest_user_content(state) for word in ["取消", "算了", "否", "不删"]):
                update["pending_delete_file"] = ""

    return update

def tool_executor_node(state: AgentState):
    """Execute model-requested tool calls and return ToolMessage objects to the model."""
    print("\n🛠️ [Tool Executor] 正在执行模型请求的工具调用...")
    ai_message = _latest_ai_message(state)
    if not _has_tool_calls(ai_message):
        return {}

    tool_messages = []
    pending_update = {}
    last_user_text = _latest_user_content(state)
    pending_file = state.get("pending_delete_file", "")
    writing_stage = state.get("writing_stage", "")

    for tool_call in ai_message.tool_calls:
        name = tool_call.get("name")
        args = tool_call.get("args") or {}
        tool_call_id = tool_call.get("id")

        if writing_stage == "local_retrieval" and name != "retrieve_papers":
            result = f"Plan-Solve 本地检索阶段只允许调用 retrieve_papers，已拒绝工具：{name}"
        elif writing_stage == "wiki_fallback" and name != "search_wikipedia":
            result = f"Plan-Solve Wikipedia fallback 阶段只允许调用 search_wikipedia，已拒绝工具：{name}"
        else:
            # 使用动态工具查找：先查核心工具，再查 skill 注册表
            tool_obj = get_tool_by_name(name)
            if tool_obj is None:
                result = f"未知工具：{name}"
            elif name == "delete_from_db":
                filename = args.get("filename", "")
                confirmed = pending_file == filename and _is_delete_confirmation(last_user_text)
                if not confirmed:
                    pending_update["pending_delete_file"] = filename
                    result = (
                        f"删除操作已挂起，尚未真正执行。请用户确认是否删除文件：{filename}。\n"
                        "只有用户明确回复确认后，才能再次调用 delete_from_db 执行删除。"
                    )
                else:
                    try:
                        result = tool_obj.invoke(args)
                        pending_update["pending_delete_file"] = ""
                    except Exception as e:
                        result = f"工具执行失败：{e}"
            else:
                try:
                    result = tool_obj.invoke(args)
                except Exception as e:
                    result = f"工具执行失败：{e}"

        result_text = _serialize_tool_result(result)
        print(f"   -> {name}: {result_text[:200]}")
        tool_messages.append(
            ToolMessage(content=result_text, tool_call_id=tool_call_id, name=name)
        )

    status = "\n\n".join(message.content for message in tool_messages)
    return {"messages": tool_messages, "db_operation_status": status, **pending_update}

# ==========================================
# 🌟 长文写作流水线 (Plan and Execute 核心)
# ==========================================

def planner_node(state: AgentState):
    """Planner: 生成宏观规划，并强制输出 JSON 格式的任务清单"""
    print("\n🧭 [Planner] 正在制定综述写作计划，拆解任务清单...")
    requirement = _latest_user_content(state)
    summary = state.get("summary", "")

    prompt = SystemMessage(
        content=(
            "你是科研综述写作 Planner。你的任务是将用户的写作需求拆解为一个个具体章节的子任务。\n"
            "请严格按照 JSON 格式输出一个包含章节标题和目标的任务数组。\n"
            "示例：[\"撰写引言：介绍背景与动机\", \"撰写方法：详细说明算法架构\", \"撰写结论与展望\"]\n"
            "只输出 JSON 数组，不要输出任何其他解释性文字！"
        )
    )
    user_prompt = HumanMessage(
        content=(
            f"【用户写作需求】\n{requirement}\n\n"
            f"【长期记忆摘要】\n{summary if summary else '无'}\n\n"
            "请生成 JSON 格式的写作任务清单："
        )
    )

    response = llm.invoke([prompt, user_prompt])
    
    # 提取 JSON 清单
    try:
        raw_content = response.content.strip()
        raw_content = re.sub(r"^```json", "", raw_content, flags=re.IGNORECASE).strip()
        raw_content = re.sub(r"```$", "", raw_content).strip()
        plan_list = json.loads(raw_content)
    except Exception as e:
        print(f"⚠️ 解析计划失败，采用兜底: {e}")
        plan_list = [f"撰写关于 {requirement} 的学术文章"]

    print(f"📋 [生成清单] 共有 {len(plan_list)} 个子任务等待执行。")
    
    return {
        "messages": [response],
        "writing_requirement": requirement,
        "writing_plan": str(plan_list),
        "plan_list": plan_list,          # 🌟 注入动态待办清单
        "current_task": "",
        "past_steps": [],                # 🌟 初始化已完成的历史记录
        "writing_sections": [],          # 🌟 初始化正文碎片容器
        "writing_stage": "planned",
        "writing_error": ""
    }

def executor_node(state: AgentState):
    """Executor: 从清单中弹出一个任务，并为其调用工具查资料"""
    plan_list = state.get("plan_list", [])
    past_steps = state.get("past_steps", [])
    requirement = state.get("writing_requirement", "")
    
    if not plan_list:
        return {}

    # 🌟 每次只抽取清单里的第一个任务
    current_task = plan_list[0]
    remaining_plan = plan_list[1:]
    
    print(f"\n🚀 [Executor] 正在专注执行子任务: 【{current_task}】")
    print(f"   (剩余未做任务数: {len(remaining_plan)})")

    system_prompt = SystemMessage(
        content=(
            "你是 Plan-Solve 架构中的 Executor。你的任务是为【当前待撰写章节】检索充足的文献支撑。\n"
            "只能调用 retrieve_papers 检索本地向量库，不允许调用其他工具，不允许写正文。\n"
            "请发起必要的文献检索调用以支撑当前任务。"
        )
    )
    user_prompt = HumanMessage(
        content=(
            f"【全局目标】{requirement}\n\n"
            f"【已完成历史】\n{past_steps}\n\n"
            f"【🚨 当前需要专注的任务】\n{current_task}\n\n"
            "请针对当前任务检索资料："
        )
    )

    response = _make_agent_llm().invoke([system_prompt, user_prompt])

    return {
        "messages": [response],
        "current_task": current_task,
        "plan_list": remaining_plan,    # 🌟 更新状态，剔除已抽取的任务
        "writing_stage": "local_retrieval"
    }

def evidence_assessor_node(state: AgentState):
    """Assess local evidence and decide whether Wikipedia fallback is needed."""
    print("\n🔎 [Evidence Assessor] 正在判断当前任务的本地证据是否足够...")
    evidence = _recent_tool_evidence(state)
    current_task = state.get("current_task", "")

    system_prompt = SystemMessage(
        content=(
            "你是证据评估执行器。请判断刚检索到的证据是否足以支撑当前特定章节任务。\n"
            "如果证据明显不足或缺少基本背景，请调用 search_wikipedia 补充。\n"
            "如果证据足够，请直接回复：LOCAL_EVIDENCE_SUFFICIENT。\n"
            "本阶段绝对不要起草正文内容。"
        )
    )
    user_prompt = HumanMessage(
        content=(
            f"【当前章节任务】\n{current_task}\n\n"
            f"【最新检索证据】\n{evidence if evidence else '无'}\n\n"
            "证据是否充分？"
        )
    )

    response = _make_agent_llm().invoke([system_prompt, user_prompt])
    return {
        "messages": [response],
        "writing_evidence": evidence,
        "writing_stage": "wiki_fallback" if _has_tool_calls(response) else "evidence_ready",
    }

def solver_node(state: AgentState):
    """Solver: 具备全局视野的章节起草器（承前启后）"""
    print("\n✍️ [Solver] 正在结合上下文，起草当前章节...")
    
    current_task = state.get("current_task", "未知任务")
    requirement = state.get("writing_requirement", "")
    remaining_tasks = state.get("plan_list", []) 
    writing_sections = state.get("writing_sections", [])
    past_steps = state.get("past_steps", [])
    
    # 构建“后视镜”：让模型看到之前写了什么
    previous_full_text = "\n\n".join(writing_sections) if writing_sections else "（这是文章的第一节，尚无前文）"
    
    # 获取本节点的检索弹药
    latest_context = _recent_tool_evidence(state)

    system_prompt = SystemMessage(
        content=(
            "你是一位顶尖的学术写手。你正处于长文流水线中，负责撰写【某一个特定章节】。\n\n"
            "【绝对禁忌】：\n"
            "1. 严禁越界：只写当前任务要求的范围！不要提前写下文计划涵盖的内容。\n"
            "2. 严禁重复：仔细阅读【已完成前文】，不要重复相同的解释。\n"
            "3. 完美衔接：你输出的第一句话必须能和前文自然衔接。\n"
            "4. 证据驱动：必须使用【本章检索证据】，并标注行内引用。"
        )
    )
    
    user_prompt = HumanMessage(
        content=(
            f"【全局文章主题】\n{requirement}\n\n"
            f"--- 承前：已完成的前文 ---\n{previous_full_text}\n---------------------\n\n"
            f"【🚨 你当前必须专注撰写的章节】\n{current_task}\n\n"
            f"【启后：将来要写的章节（请勿抢戏）】\n{remaining_tasks}\n\n"
            f"【本章检索证据】\n{latest_context}\n\n"
            "请直接输出当前章节的学术正文："
        )
    )
    
    response = llm.invoke([system_prompt, user_prompt])
    section_content = response.content
    
    step_log = f"任务 [{current_task}] -> 已完成"
    print(f" ✅ {step_log}")
    
    return {
        "messages": [response],
        "writing_sections": writing_sections + [section_content], # 🌟 追加新碎片
        "past_steps": past_steps + [step_log],                    # 🌟 历史打勾
        "writing_stage": "section_solved"
    }

def review_node(state: AgentState):
    """Review: check logic, evidence grounding, and citations."""
    print("\n🧪 [Review] 所有章节拼装完毕，正在进行全篇逻辑与引用审查...")
    draft = "\n\n".join(state.get("writing_sections", []))
    if not draft:
        return {"writing_error": "Review 阶段失败：没有综述草稿。"}

    system_prompt = SystemMessage(
        content=(
            "你是严谨的学术审稿人。请审查全文的逻辑连贯性、证据支撑和行文规范。\n"
            "只输出具体的审查意见和修改建议，不要重写全文。"
        )
    )
    response = llm.invoke([system_prompt, HumanMessage(content=f"【全文草稿】\n{draft}\n\n请审查。")])
    return {"messages": [response], "writing_review": response.content, "writing_stage": "reviewed"}

def merge_node(state: AgentState):
    """Merge: produce the final review."""
    print("\n🧩 [Merge] 正在结合审查意见，润色输出最终文章...")
    draft = "\n\n".join(state.get("writing_sections", []))
    review = state.get("writing_review", "")
    requirement = state.get("writing_requirement", "")
    
    system_prompt = SystemMessage(
        content=(
            "你是学术中文主编。请根据审稿意见对拼接后的草稿进行终极全文润色。\n"
            "输出需包含完美的学术分节结构、流畅的语言和文末统一的参考文献列表。\n"
            "切勿生造证据。"
        )
    )
    response = llm.invoke([
        system_prompt,
        HumanMessage(content=f"【全局主题】\n{requirement}\n\n【初稿】\n{draft}\n\n【审稿意见】\n{review}\n\n请输出最终定稿。")
    ])
    
    return {"messages": [response], "retrieved_context": response.content, "writing_stage": "done"}

def memory_summarize_node(state: AgentState):
    """Compress long conversation memory and trim old short-term messages."""
    summary = state.get("summary", "")
    messages = state.get("messages", [])

    if len(messages) <= 40:
        return {}

    print("\n🗜️ [Memory] 对话过长，正在执行记忆压缩与修剪...")
    msgs_to_summarize = messages[:-20]
    prompt = (
        "你是一个记忆压缩专家。\n"
        "请将以下【新对话】的核心内容无缝融合到【现有摘要】中。\n"
        "要求：极其精简，保留专业术语，摒弃废话。\n\n"
        f"【现有摘要】: {summary if summary else '无'}\n\n"
        "【新对话】:"
    )

    response = llm.invoke([SystemMessage(content=prompt)] + msgs_to_summarize)
    delete_messages = [RemoveMessage(id=m.id) for m in msgs_to_summarize if m.id]

    return {"summary": response.content, "messages": delete_messages}

# ==========================================
# 路由条件函数
# ==========================================
def should_continue(state: AgentState):
    ai_message = _latest_ai_message(state)
    if _has_tool_calls(ai_message):
        return "tool_executor"
    return "summarize"

def route_after_tool_executor(state: AgentState):
    stage = state.get("writing_stage", "")
    if stage == "local_retrieval":
        return "evidence_assessor_node"
    if stage == "wiki_fallback":
        return "solver_node"
    return "agent_brain"

def route_after_assessor(state: AgentState):
    ai_message = _latest_ai_message(state)
    if _has_tool_calls(ai_message):
        return "tool_executor"
    return "solver_node"

def route_after_solver(state: AgentState):
    """核心清单检查站：只要还有任务，就强制打回 Executor"""
    remaining_tasks = state.get("plan_list", [])
    if len(remaining_tasks) > 0:
        print(f" 🔄 [路由调度] 清单仍有 {len(remaining_tasks)} 项任务待办，掉头返回 Executor 继续工作...")
        return "executor_node"
    
    print(" 🏁 [路由调度] 所有章节子任务均已闭环完成，放行进入全篇 Review...")
    return "review_node"