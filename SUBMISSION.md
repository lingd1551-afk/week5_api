# Week 5 API - 作业提交说明

## 作业要求完成情况

| 要求 | 完成情况 |
|-----|---------|
| 将第一周 RAG 作业封装成 REST API | ✅ 已完成 |
| RAG 部分调用 ChatGPT 的 API | ✅ 使用 OpenAI gpt-3.5-turbo 生成答案 |
| 从 environment 中读取 API Key | ✅ 使用 .env 和 python-dotenv |
| 整体用 Flask 封装 | ✅ Flask 框架 |

## 快速运行

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置环境变量（复制 .env.example 为 .env，填入 OPENAI_API_KEY）
cp .env.example .env

# 3. 启动 API 服务器
python api.py

# 4. 另开终端，运行测试
python test_api.py
```

## API 接口

- **POST /api/ask** - 核心 RAG 问答
- **GET /api/health** - 健康检查
- **GET /api/stats** - 统计信息
