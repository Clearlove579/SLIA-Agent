import streamlit as st
import uuid
import json
import os
from langchain_core.messages import HumanMessage
from agent import app 

# =========================
# 1. UI 独立持久化账本系统
# =========================
SESSION_FILE = "chat_sessions.json"
HISTORY_DIR = "./ui_chat_histories"  # 专门存放前端完整聊天记录的文件夹

# 确保文件夹存在
os.makedirs(HISTORY_DIR, exist_ok=True)

def load_sessions():
    if os.path.exists(SESSION_FILE):
        with open(SESSION_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"默认文献研讨": str(uuid.uuid4())}

def save_sessions(sessions):
    with open(SESSION_FILE, "w", encoding="utf-8") as f:
        json.dump(sessions, f, ensure_ascii=False, indent=2)

sessions = load_sessions()

# =========================
# 页面配置与侧边栏
# =========================
st.set_page_config(page_title="AI 学术助手", layout="wide")

with st.sidebar:
    st.header("🗂️ 会话管理")
    
    session_names = list(sessions.keys())
    selected_session = st.selectbox("当前对话", session_names)
    st.session_state.thread_id = sessions[selected_session]
    
    st.divider()
    
    new_session_name = st.text_input("新建研讨主题名称:")
    if st.button("➕ 创建新会话", use_container_width=True):
        if new_session_name and new_session_name not in sessions:
            sessions[new_session_name] = str(uuid.uuid4())
            save_sessions(sessions)
            st.rerun()
            
    if st.button("🗑️ 删除当前会话", use_container_width=True):
        if len(sessions) > 1:
            thread_to_delete = sessions[selected_session]
            
            # ==========================================
            # 1. 物理抹除：前端视觉账本 (JSON)
            # ==========================================
            history_path = os.path.join(HISTORY_DIR, f"{thread_to_delete}.json")
            if os.path.exists(history_path):
                os.remove(history_path)
                
            # ==========================================
            # 2. 🌟 物理抹除：后端潜意识账本 (SQLite)
            # ==========================================
            try:
                import sqlite3
                conn = sqlite3.connect("agent_memory.db")
                cursor = conn.cursor()
                
                # LangGraph 底层主要使用这两张表来存图状态，精准狙击 thread_id
                cursor.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_to_delete,))
                cursor.execute("DELETE FROM checkpoint_writes WHERE thread_id = ?", (thread_to_delete,))
                
                # 如果你的 LangGraph 是最新版本，可能还会用到 blobs 表，顺手带上防遗漏
                cursor.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('checkpoint_blobs','blobs');"
                )
                existing = {row[0] for row in cursor.fetchall()}
                if "checkpoint_blobs" in existing:
                    cursor.execute("DELETE FROM checkpoint_blobs WHERE thread_id = ?", (thread_to_delete,))
                if "blobs" in existing:
                    cursor.execute("DELETE FROM blobs WHERE thread_id = ?", (thread_to_delete,))

                
                conn.commit()
                conn.close()
            except Exception as e:
                # 如果表不存在或有变动，不影响前端主流程，打个日志就行
                st.toast(f"清理底层数据库遇到小问题: {e}")

            # ==========================================
            # 3. 清理目录索引
            # ==========================================
            del sessions[selected_session]
            save_sessions(sessions)
            
            # 强制页面刷新
            st.rerun()
        else:
            st.error("至少保留一个会话！")

st.title(f"🧬 学术智能体 - {selected_session}")

# =========================
# 2. 读取 UI 专属的完整聊天记录
# =========================
history_file = os.path.join(HISTORY_DIR, f"{st.session_state.thread_id}.json")

def load_ui_history():
    if os.path.exists(history_file):
        with open(history_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_ui_history(history):
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

# 拉取完整历史
ui_messages = load_ui_history()

# 🚀 探秘后端的“潜意识” (可选展示，方便你观察它的压缩过程)
config = {"configurable": {"thread_id": st.session_state.thread_id}}
backend_state = app.get_state(config)
current_summary = backend_state.values.get("summary", "")

if current_summary:
    with st.expander("👁️ [Debug] 查看大模型当前被压缩的潜意识 (用户无需关注)", expanded=False):
        st.caption("后端已把旧对话抹除，替换为以下摘要喂给大模型：")
        st.info(current_summary)

# 渲染前端的完整视觉历史（哪怕聊了100轮，这里全都有）
for msg in ui_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# =========================
# 3. 交互流 (用户新输入)
# =========================
if prompt := st.chat_input("输入指令（查文献、删文件、写综述）..."):
    
    # 1. 用户的输入上屏，并立刻存入 UI 账本
    with st.chat_message("user"):
        st.markdown(prompt)
    ui_messages.append({"role": "user", "content": prompt})
    save_ui_history(ui_messages)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        # 2. 带着随机 ID 传给后端（后端会自动走它的短记忆/摘要压缩逻辑）
        input_state = {"messages": [HumanMessage(content=prompt, id=str(uuid.uuid4()))]}
        
        with st.status("🧠 智能体正在调度后端...", expanded=True) as status:
            try:
                for event in app.stream(input_state, config=config):
                    for node_name, state_update in event.items():
                        print("NODE =", node_name)
                        print("STATE =", state_update)

                        if state_update is None:
                            continue
                        if "db_operation_status" in state_update:
                            status_msg = state_update['db_operation_status']
                            if status_msg:
                                status.write(f"⚙️ **{node_name}**: {status_msg}")
                                if any(k in status_msg for k in ["回复", "取消", "完成", "失败", "为空", "拒绝"]):
                                    full_response += status_msg + "\n\n"
                                
                        elif "retrieved_context" in state_update:
                            status.write(f"✅ **{node_name}**: 生成完毕")
                            full_response += state_update['retrieved_context'] + "\n\n"
                            
                        elif "summary" in state_update:
                            status.write("🗜️ **海马体**: 后端已执行记忆压缩与旧数据清理，UI 历史不受影响")
                            
                status.update(label="✨ 执行完毕", state="complete", expanded=False)
                
            except Exception as e:
                import traceback
                traceback.print_exc()
                status.update(label="❌ 发生错误", state="error", expanded=False)
                full_response = f"后端执行失败: {e}"
        
        if not full_response:
            full_response = "操作已在后端完成。"
            
        message_placeholder.markdown(full_response.strip())
        
        # 3. 助手的回复存入 UI 账本
        ui_messages.append({"role": "assistant", "content": full_response.strip()})
        save_ui_history(ui_messages)
        
        # 刷新页面状态
        st.rerun()