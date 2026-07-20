# 🧬 Paper Agent — AI 学术智能体

基于多智能体协作的科研文献助手。支持**文献入库与混合检索**、**长文综述自动写作**、以及 **Nature 级学术润色/起草**，全部通过自然语言交互完成。

---

## ✨ 核心功能

| 功能 | 说明 |
|------|------|
| 📥 **文献入库** | 拖入 PDF → 自动解析为 Markdown → LLM 提取元数据 → 分块写入向量库 |
| 🔍 **混合检索** | BM25 稀疏检索 + Dense 向量检索 → RRF 融合 → Cross-Encoder 重排序 |
| 💬 **文献问答** | 自然语言提问，基于本地文献库检索后回答，自动改写关键词并标注引用 |
| ✍️ **综述写作** | Plan → Execute → Evidence Assess → Solve → Review → Merge 六阶段流水线 |
| 🖊️ **Nature 润色** | 按章节/论文类型/目标期刊，加载对应写作模板和语言风格指南进行润色 |
| 📝 **Nature 起草** | 从零起草论文章节（摘要/引言/方法/讨论等），遵循 Nature 系列期刊规范 |
| 🗜️ **记忆压缩** | 对话超过 40 轮自动生成摘要，删除旧消息，保持上下文窗口可控 |
| 🔌 **Skill 插件** | 可扩展的 Skill 系统，支持从本地/URL/配置文件动态加载新工具 |

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit UI                         │
│              (前端聊天界面 / 会话管理 / Debug 面板)        │
└──────────────────────┬──────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────┐
│                 LangGraph Agent                         │
│  ┌──────────┐  ┌──────────┐  ┌───────────────────────┐ │
│  │ Planner  │→│ Executor │→│ Evidence Assessor      │ │
│  │ (任务拆解) │  │ (章节检索) │  │ (证据充分性判断)       │ │
│  └──────────┘  └──────────┘  └──────────┬────────────┘ │
│                                         │               │
│  ┌──────────┐  ┌──────────┐  ┌──────────▼────────────┐ │
│  │  Merge   │←│  Review  │←│  Solver                │ │
│  │ (终稿合成) │  │ (全文审查) │  │ (章节撰写 + 承前启后)   │ │
│  └──────────┘  └──────────┘  └───────────────────────┘ │
│                                                         │
│  ┌──────────────────────────────────────────────────┐  │
│  │              Agent Brain (日常问答路由)             │  │
│  └──────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────┐  │
│  │           Memory Summarize (记忆压缩)              │  │
│  └──────────────────────────────────────────────────┘  │
└──────────────────────┬──────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────┐
│                  检索基础设施                             │
│  ┌──────────┐  ┌───────────┐  ┌────────────────────┐  │
│  │  Milvus  │  │ OpenSearch│  │ BGE-Reranker-v2-m3 │  │
│  │(Dense 向量)│  │  (BM25)   │  │  (Cross-Encoder)   │  │
│  └──────────┘  └───────────┘  └────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

### 两种工作回路

| 回路 | 触发条件 | 流程 |
|------|---------|------|
| **快速短程** | 日常问答、文献增删查 | Agent Brain → Tool Executor → Summarize |
| **深度长程** | 综述/长文写作请求 | Planner → Executor → Evidence → Solver → Review → Merge |

---

## 🛠️ 技术栈

### 大模型 & 向量化

| 组件 | 技术 | 说明 |
|------|------|------|
| LLM | **Qwen2.5:7B** (via Ollama) | 本地部署的对话与写作模型 |
| Embedding | **BGE-M3** (via Ollama) | 1024 维稠密向量，多语言支持 |
| Reranker | **BAAI/bge-reranker-v2-m3** | Cross-Encoder 精排，FP16 推理 |

### 检索引擎

| 组件 | 技术 | 用途 |
|------|------|------|
| 向量数据库 | **Milvus 2.4** (standalone) | 稠密向量 ANN 检索 (COSINE) |
| 全文检索 | **OpenSearch 2.11** | BM25 稀疏检索 |
| 融合策略 | **RRF** (k=60) + Cross-Encoder | 混合检索 + 重排序 |

### 多智能体框架

| 组件 | 技术 | 说明 |
|------|------|------|
| Agent 框架 | **LangGraph** | 状态图编排，含条件路由与循环 |
| 对话记忆 | **SQLite** (LangGraph SqliteSaver) | Checkpoint 持久化 + 自动摘要压缩 |
| 工具调用 | **LangChain Tool Calling** | 统一工具接口，动态绑定 |

### 前端 & 基础设施

| 组件 | 技术 |
|------|------|
| UI | **Streamlit** |
| PDF 解析 | **pymupdf4llm** |
| 外部搜索 | **Google Scholar** (scholarly) + **Wikipedia API** |
| 容器化 | **Docker Compose** (Milvus + etcd + MinIO + OpenSearch) |

---

## 🚀 快速开始

### 前置要求

| 依赖 | 最低版本 | 说明 |
|------|---------|------|
| Python | 3.10+ | |
| Docker + Docker Compose | — | 运行 Milvus / OpenSearch 等后端服务 |
| Ollama | — | 本地运行 LLM 和 Embedding 模型 |
| 磁盘空间 | ≥ 20 GB | Docker 镜像 + 模型文件 + 文献 PDF |

### 1. 安装 Ollama 模型

```bash
# 安装 Ollama 后拉取所需模型
ollama pull qwen2.5:7b
ollama pull bge-m3
```

### 2. 启动后端服务

```bash
# 启动 Milvus (etcd + MinIO) + OpenSearch
docker compose up -d
```

首次启动会拉取镜像，等待所有容器进入 healthy 状态：

```bash
docker compose ps
# 确认 milvus-etcd / milvus-minio / milvus-standalone / opensearch-node 均正常运行
```

### 3. 安装 Python 依赖

```bash
# 推荐使用虚拟环境
python -m venv .venv
source .venv/bin/activate

# 安装依赖
pip install streamlit langgraph langchain langchain-openai langchain-ollama \
    pymupdf4llm pymilvus opensearchpy FlagEmbedding scholarly pyyaml
```

### 4. 启动应用

```bash
streamlit run app.py
```

浏览器访问 `http://localhost:8501`。

### 5. 入库第一篇文献

1. 将 PDF 放入 `./downloads/` 目录
2. 在聊天框输入：**"把 xxx.pdf 入库"**
3. Agent 会自动完成 PDF 解析 → 元数据提取 → 分块 → 双写 Milvus + OpenSearch

---

## 📂 项目结构

```
paper_Agent/
├── app.py                    # Streamlit 前端主入口
├── agent.py                  # LangGraph 工作流定义
├── nodes.py                  # 所有 Agent 节点实现
├── state.py                  # 状态类型定义
├── tools.py                  # 工具注册 & Skill 集成层
├── db_tools.py               # 数据库操作 (Milvus/OpenSearch 读写)
├── memory.py                 # SQLite 对话记忆
├── llm_service.py            # LLM 服务封装
├── skill_registry.py         # Skill 注册中心
├── skill_interface.py        # Skill 抽象接口
├── nature_skill_loader.py    # Nature 学术写作 Skill 加载器
├── docker-compose.yml        # Docker 服务编排
├── skills_config.json        # Skill 配置文件
├── skills/                   # Skill 插件目录
│   ├── arxiv_search.py       # ArXiv 论文搜索
│   ├── pubmed_search.py      # PubMed 论文搜索
│   ├── text_utils.py         # 文本工具
│   ├── nature-polishing/     # Nature 润色 Skill
│   └── nature-writing/       # Nature 写作 Skill
├── downloads/                # PDF 暂存目录 (不被 git 追踪)
├── volumes/                  # Docker 持久化数据 (不被 git 追踪)
└── test_*.py                 # 测试文件
```

---

## 🎮 使用示例

### 文献问答

```
用户: 蛋白质功能预测中常用的图神经网络架构有哪些？
Agent: [检索本地文献] → 总结 GCN, GAT, GIN 等方法，带文献引用来源
```

### 综述写作

```
用户: 写一篇关于"深度学习在蛋白质功能预测中的应用"的综述
Agent: [Plan] 拆分为 4-6 个章节
       → [Execute] 逐章检索文献
       → [Solve] 承前启后撰写每一节
       → [Review] 审查逻辑与引用
       → [Merge] 输出最终定稿（含参考文献列表）
```

### Nature 级润色

```
用户: 帮我把这段摘要润色成 Nature Communications 风格：[粘贴文本]
Agent: [调用 nature_polishing] → 按期刊风格改写
```

---

## ⚙️ 配置说明

### LLM 地址

默认连接本地 Ollama（`http://172.25.176.1:11434`），修改方式：

- `nodes.py` 第 11-16 行：`ChatOpenAI` 的 `base_url` 参数
- `db_tools.py` 第 30-33 行：`OllamaEmbeddings` 的 `base_url` 参数
- `nature_skill_loader.py` 第 215 行：`run_nature_skill` 的 `llm_base_url`

### Milvus / OpenSearch

默认连接 `localhost:19530` (Milvus) 和 `localhost:9200` (OpenSearch)，在 `db_tools.py` 中修改。

---

## 🔮 Roadmap

- [ ] 支持更多 LLM 后端（OpenAI / Anthropic / 本地 vLLM）
- [ ] PDF 图表理解（多模态）
- [ ] 文献引用图谱可视化
- [ ] 写作任务断点续写
- [ ] Web 搜索增强（Semantic Scholar / PubMed API）

---

## 📄 License

MIT
