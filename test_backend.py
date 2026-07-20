from agent import app
from langchain_core.messages import HumanMessage
import uuid

print("="*60)
print(" 🧪 后端引擎直连测试 (绕过 UI 前端)")
print("="*60)

# 1. 准备测试的会话 ID 和问题
config = {"configurable": {"thread_id": str(uuid.uuid4())}}
test_query = "AMPI-GO用了哪几个数据集？"

print(f"\n🧑 测试输入: {test_query}\n")
print("🧠 引擎启动，正在进行意图路由与多路检索...\n")

# 2. 构造状态机输入包
input_state = {"messages": [HumanMessage(content=test_query)]}

# 3. 流式监听底层节点流转
try:
    for event in app.stream(input_state, config=config):
        for node_name, state_update in event.items():
            if state_update is None:
                continue
            
            # 捕获检索与问答节点的输出
            if "retrieved_context" in state_update:
                print(f"✅ [{node_name} 节点生成结果]:\n")
                print(state_update["retrieved_context"])
                
            # 捕获库管节点的输出（防误触发）
            elif "db_operation_status" in state_update:
                print(f"⚙️ [{node_name} 节点动作]: {state_update['db_operation_status']}")
                
except Exception as e:
    print(f"\n❌ 后端执行崩溃: {e}")