# week5 API

将第一周的RAG作业封装成REST API

**作业要求：**
- RAG部分调用ChatGPT的API
- 从environment中读取API Key
- Call OpenAI API 部分
- 整体用flask封装

-- 1 of 3 --

---

## 一、RAG 实现说明

本作业基于第一周的 RAG 项目（rag-qa），将 RAG 检索增强生成功能封装成 REST API。

**RAG 流程：**
1. **检索**：用户提问 → FAISS 向量检索 → 获取相关文档片段
2. **生成**：将检索到的上下文 + 用户问题 → 调用 ChatGPT API → 生成答案
3. **Embedding**：当 FAISS 索引维度为 1024 时，自动使用自定义 Embedding API；维度为 1536 时使用 OpenAI Embedding

**技术栈：**
- 后端框架：Flask
- 向量数据库：FAISS
- Embedding：自定义 API（embedding.py）/ OpenAI text-embedding-3-small
- 生成模型：OpenAI GPT-3.5-turbo
- 环境变量：python-dotenv

-- 2 of 3 --

---

## 二、项目结构

```
week5_api/
├── api.py              # Flask API 服务器（主入口）
├── embedding.py        # Embedding 模块（调用自定义 API 获取向量）
├── test_api.py         # API 测试脚本
├── requirements.txt    # Python 依赖
├── .env.example        # 环境变量示例
├── .env                # 环境变量配置（需自行创建，含 OPENAI_API_KEY）
├── faiss_index/        # FAISS 向量索引（从 rag-qa 项目复制）
│   ├── faiss.index
│   └── metadata.pkl
└── README.md
```

**核心文件说明：**
- **api.py**：Flask 应用，提供 /api/ask、/api/health、/api/stats 接口；加载 FAISS 索引，实现检索 + ChatGPT 生成
- **embedding.py**：封装自定义 Embedding API 调用，当索引维度非 1536 时用于向量检索
- **test_api.py**：测试健康检查、统计信息、问答接口

-- 3 of 3 --

---

## 三、环境配置与运行

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖：flask, flask-cors, python-dotenv, openai, requests, numpy, faiss-cpu

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入：
# OPENAI_API_KEY=sk-xxx
# EMBEDDING_URL=http://test.2brain.cn:9800/v1/emb  （可选，自定义 Embedding 时使用）
```

### 3. 准备 FAISS 索引

从 rag-qa 项目复制：

```bash
mkdir -p faiss_index
cp ../rag-qa/backend/faiss_index/faiss.index ./faiss_index/
cp ../rag-qa/backend/faiss_index/metadata.pkl ./faiss_index/
```

-- 4 of 5 --

---

## 四、后端测试

### 开启后端 service

```bash
cd week5_api
python api.py
```

服务器启动于 http://localhost:5003

### 调用 api 测试

在另一个终端运行：

```bash
cd week5_api
python test_api.py
```

测试脚本会依次调用：
- GET /api/health（健康检查）
- GET /api/stats（统计信息）
- POST /api/ask（问答，需 OpenAI 额度）

### 使用 curl 测试

```bash
curl http://localhost:5003/api/health

curl -X POST http://localhost:5003/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "文档的主要内容是什么？"}'
```

-- 5 of 5 --

---

## 五、API 接口详解

### 1. 问答接口（核心 RAG 功能）

**POST** `/api/ask`

请求体：
```json
{
    "question": "你的问题"
}
```

成功响应：
```json
{
    "answer": "AI 基于文档生成的回答",
    "success": true,
    "sources_count": 5
}
```

失败响应：
```json
{
    "error": "错误信息",
    "success": false
}
```

### 2. 健康检查

**GET** `/api/health`

响应示例：
```json
{
    "status": "ok",
    "index_loaded": true,
    "document_count": 59
}
```

### 3. 统计信息

**GET** `/api/stats`

响应示例：
```json
{
    "total_documents": 59,
    "dimension": 1024,
    "embedding_model": "text-embedding-3-small",
    "chat_model": "gpt-3.5-turbo"
}
```

---

## 六、作业要求完成情况

| 要求 | 完成情况 |
|-----|---------|
| 将第一周 RAG 作业封装成 REST API | ✅ 已完成 |
| RAG 部分调用 ChatGPT 的 API | ✅ 使用 gpt-3.5-turbo 生成答案 |
| 从 environment 中读取 API Key | ✅ .env + python-dotenv |
| 整体用 Flask 封装 | ✅ Flask 框架 |

**参考：**
- api.py 思路参考：https://github.com/yiwei41/beegalaxy-rag/blob/master/api.py
- test_api.py 思路参考：https://github.com/yiwei41/beegalaxy-rag/blob/master/test_api.py

---

## 七、核心代码

### api.py（Flask API 服务器）

```python
"""
Week 5 作业：RAG REST API
将RAG功能封装成Flask REST API
调用ChatGPT的API，从environment中读取API Key
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import pickle
import numpy as np
import faiss
from openai import OpenAI
from dotenv import load_dotenv
from embedding import get_embedding_vector as local_get_embedding

load_dotenv()

app = Flask(__name__)
CORS(app)

# 从环境变量读取API Key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("请设置OPENAI_API_KEY环境变量")

client = OpenAI(api_key=OPENAI_API_KEY)
CHAT_MODEL = "gpt-3.5-turbo"

@app.route('/api/ask', methods=['POST'])
def ask():
    """问答接口 - 核心RAG功能"""
    try:
        data = request.get_json()
        question = data.get('question', '').strip()
        if not question:
            return jsonify({'error': '问题不能为空', 'success': False}), 400
        
        search_results = search(query=question, top_k=5)
        if not search_results:
            return jsonify({'answer': '没有找到相关文档信息', 'success': True, 'sources_count': 0})
        
        context = "\n\n".join([f"[片段 {i+1}] {r['text']}" for i, r in enumerate(search_results)])
        answer = generate_answer(context_text=context, user_question=question)
        
        return jsonify({'answer': answer, 'success': True, 'sources_count': len(search_results)})
    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500

def generate_answer(context_text: str, user_question: str) -> str:
    """调用ChatGPT生成答案"""
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": "基于文档内容用简洁语言回答问题，150字以内"},
            {"role": "user", "content": f"文档内容：\n{context_text}\n\n用户问题：{user_question}\n请提供简洁答案："}
        ],
        max_tokens=200,
        temperature=0.3
    )
    return response.choices[0].message.content.strip()

if __name__ == '__main__':
    init_faiss()
    app.run(host='0.0.0.0', port=5003, debug=True, use_reloader=False)
```

### embedding.py（Embedding 模块）

```python
"""
Embedding 模块：调用自定义 Embedding API 获取文本向量
"""
import os
import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv()
EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://test.2brain.cn:9800/v1/emb")

def local_embedding(inputs):
    """从 Embedding 服务获取文本向量"""
    response = requests.post(EMBEDDING_URL, json={"texts": inputs}, 
                            headers={"Content-Type": "application/json"}, timeout=30)
    response.raise_for_status()
    result = response.json()
    vectors = result.get("data", {}).get("text_vectors") or result.get("text_vectors")
    return vectors if vectors else [result]

def get_embedding_vector(text: str) -> np.ndarray:
    """获取单个文本的向量嵌入"""
    vectors = local_embedding([text])
    embedding = np.array(vectors[0], dtype=np.float32)
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    return embedding
```

### test_api.py（API 测试脚本）

```python
"""
测试 API 服务器
Usage: python test_api.py
"""
import requests
import json

API_BASE_URL = "http://localhost:5003"
API_ASK_URL = f"{API_BASE_URL}/api/ask"
API_HEALTH_URL = f"{API_BASE_URL}/api/health"

def test_ask(question: str) -> dict:
    """向 API 发送问题并获取回答"""
    headers = {"Content-Type": "application/json"}
    payload = {"question": question}
    try:
        response = requests.post(API_ASK_URL, headers=headers, json=payload)
        return response.json() if response.status_code == 200 else {"error": response.text, "success": False}
    except requests.exceptions.ConnectionError:
        return {"error": "无法连接，请先启动 python api.py", "success": False}

def main():
    print("Week 5 API 测试")
    print("-" * 40)
    health = requests.get(API_HEALTH_URL).json()
    print(f"健康检查: {health}")
    result = test_ask("请介绍一下文档的主要内容")
    print(f"问答测试: {result.get('answer', result.get('error', 'N/A'))}")

if __name__ == "__main__":
    main()
```

---

## 八、运行结果说明（可截图用于作业）

### 截图 1：后端 API 服务器启动

运行 `python api.py` 后，终端应显示类似：

```
加载FAISS索引...
索引维度(1024)与OpenAI(1536)不符，切换到自定义Embedding API
FAISS索引加载完成，共 59 个文档向量，维度 1024
==================================================
RAG API服务器启动中...
==================================================

API端点：
  - POST /api/ask     : 问答接口（核心RAG功能）
  - GET  /api/health  : 健康检查
  - GET  /api/stats   : 统计信息

服务器地址: http://localhost:5003
==================================================
 * Running on http://127.0.0.1:5003
Press CTRL+C to quit
```

### 截图 2：API 测试结果

在另一终端运行 `python test_api.py`，输出示例：

```
============================================================
Week 5 API 测试
============================================================

[1] 测试健康检查接口 (GET /api/health)
----------------------------------------
响应: {
  "document_count": 59,
  "index_loaded": true,
  "status": "ok"
}

[2] 测试统计信息接口 (GET /api/stats)
----------------------------------------
响应: {
  "chat_model": "gpt-3.5-turbo",
  "dimension": 1024,
  "embedding_model": "text-embedding-3-small",
  "total_documents": 59
}

[3] 测试问答接口 (POST /api/ask)
----------------------------------------
问题 1: 请介绍一下文档的主要内容
✅ 成功! / 或 ❌ 失败（若 OpenAI 额度不足会显示 429）
```

### 截图 3：curl 调用示例

```bash
# 健康检查
$ curl http://localhost:5003/api/health
{"document_count":59,"index_loaded":true,"status":"ok"}

# 问答接口
$ curl -X POST http://localhost:5003/api/ask -H "Content-Type: application/json" -d '{"question":"文档主要内容"}'
{"answer":"...","success":true,"sources_count":5}
```

### 截图建议

| 截图 | 内容 | 说明 |
|-----|------|------|
| 图1 | 运行 `python api.py` 的终端 | 证明后端 REST API 已启动 |
| 图2 | 运行 `python test_api.py` 的终端 | 证明 API 调用正常（健康检查、统计、问答） |
| 图3 | curl 命令及响应 | 可选，证明 HTTP API 可被外部调用 |

**操作步骤**：先启动 `python api.py`，再在另一终端运行 `python test_api.py`，对两个终端分别截图保存。
