# Week 5 API 作业

将RAG作业封装成REST API

## 功能特点

- ✅ RAG功能：调用ChatGPT的API进行问答
- ✅ 从environment中读取API Key
- ✅ 使用Flask框架封装REST API

## 项目结构

```
week5_api/
├── api.py              # Flask API 服务器
├── embedding.py        # Embedding 模块（自定义 API 向量化）
├── test_api.py         # API 测试脚本
├── requirements.txt    # Python 依赖
├── .env.example        # 环境变量示例
├── .env                # 环境变量配置（需自行创建）
├── faiss_index/        # FAISS索引目录（从rag-qa项目复制）
│   ├── faiss.index
│   └── metadata.pkl
└── README.md           # 说明文档
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
# 复制环境变量示例文件
cp .env.example .env

# 编辑 .env 文件，填入你的 OpenAI API Key
# OPENAI_API_KEY=sk-xxx
```

### 3. 准备FAISS索引

从已有的RAG项目复制FAISS索引：

```bash
# 创建索引目录
mkdir -p faiss_index

# 从 rag-qa 项目复制索引文件
cp ../rag-qa/backend/faiss_index/faiss.index ./faiss_index/
cp ../rag-qa/backend/faiss_index/metadata.pkl ./faiss_index/
```

### 4. 启动API服务器

```bash
python api.py
```

服务器将在 http://localhost:5003 启动

### 5. 测试API

在另一个终端运行：

```bash
python test_api.py
```

## API 接口

### 1. 问答接口 (核心RAG功能)

**POST** `/api/ask`

请求：
```json
{
    "question": "你的问题"
}
```

响应：
```json
{
    "answer": "AI生成的回答",
    "success": true,
    "sources_count": 5
}
```

### 2. 健康检查

**GET** `/api/health`

响应：
```json
{
    "status": "ok",
    "index_loaded": true,
    "document_count": 100
}
```

### 3. 统计信息

**GET** `/api/stats`

响应：
```json
{
    "total_documents": 100,
    "dimension": 1536,
    "embedding_model": "text-embedding-3-small",
    "chat_model": "gpt-3.5-turbo"
}
```

## 使用 curl 测试

```bash
# 健康检查
curl http://localhost:5003/api/health

# 问答
curl -X POST http://localhost:5003/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "文档的主要内容是什么？"}'
```

## 技术栈

- **后端框架**: Flask
- **向量数据库**: FAISS
- **Embedding模型**: OpenAI text-embedding-3-small
- **生成模型**: OpenAI GPT-3.5-turbo
- **环境变量**: python-dotenv
