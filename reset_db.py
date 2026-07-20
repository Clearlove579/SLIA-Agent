from pymilvus import MilvusClient

def interactive_drop_database():
    # 连接本地 Milvus
    client = MilvusClient("http://localhost:19530")
    
    # 1. 扫描并获取当前所有的向量库（Collections）
    try:
        collections = client.list_collections()
    except Exception as e:
        print(f"❌ 连接 Milvus 失败，请检查服务是否启动: {e}")
        return

    if not collections:
        print("ℹ️ 当前 Milvus 中没有任何向量库，无需清理。")
        return

    # 2. 打印现有的库列表供用户参考
    print("\n=== 🗄️ 当前已有的向量库列表 ===")
    for i, col in enumerate(collections):
        print(f" {i + 1}. {col}")
    print("================================")

    # 3. 让用户输入想要删除的库名
    target_name = input("\n⌨️ 请输入你想要彻底删除的【向量库名称】 (直接回车或输入 'q' 退出): ").strip()

    if target_name.lower() == 'q' or target_name == "":
        print("🛑 操作已取消。")
        return

    # 4. 校验输入的名字是否存在
    if target_name not in collections:
        print(f"❌ 错误：找不到名为 [{target_name}] 的向量库。请检查拼写是否与上方列表一致。")
        return

    # 5. 高危操作的二次拦截确认
    confirm = input(f"❗ 警告：此操作将永久抹除 [{target_name}] 及其内部所有切片和向量！是否继续？(y/n): ")
    if confirm.lower() == 'y':
        print(f"🗑️ 正在销毁向量库: {target_name} ...")
        client.drop_collection(target_name)
        print(f"✅ 成功：向量库 [{target_name}] 已被彻底删除！")
    else:
        print("🛑 操作已取消。")

if __name__ == "__main__":
    interactive_drop_database()