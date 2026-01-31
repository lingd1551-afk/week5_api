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

# 加载环境变量
load_dotenv()

app = Flask(__name__)
CORS(app)  # 允许跨域请求

# ==================== 配置 ====================
# 从环境变量读取API Key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("请设置OPENAI_API_KEY环境变量")

# 初始化OpenAI客户端（用于ChatGPT生成答案）
client = OpenAI(api_key=OPENAI_API_KEY)

# Embedding配置：支持OpenAI或自定义API（自定义时使用 embedding.py）
EMBEDDING_MODE = os.getenv('EMBEDDING_MODE', 'openai').lower()

# 模型配置
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-3.5-turbo"
OPENAI_DIMENSION = 1536  # text-embedding-3-small的向量维度

# FAISS索引路径
INDEX_FILE_PATH = "./faiss_index/faiss.index"
META_FILE_PATH = "./faiss_index/metadata.pkl"
DEFAULT_TOP_K = 5

# 全局变量：FAISS index 和 metadata
index = None
documents = None
metadatas = None
INDEX_DIMENSION = None  # 从加载的索引获取实际维度


def init_faiss():
    """初始化FAISS索引"""
    global index, documents, metadatas, INDEX_DIMENSION, EMBEDDING_MODE
    
    if os.path.exists(INDEX_FILE_PATH) and os.path.exists(META_FILE_PATH):
        print("加载FAISS索引...")
        index = faiss.read_index(INDEX_FILE_PATH)
        INDEX_DIMENSION = index.d  # 获取索引实际维度
        
        with open(META_FILE_PATH, 'rb') as f:
            data = pickle.load(f)
            documents = data['documents']
            metadatas = data['metadatas']
        
        # 根据索引维度选择Embedding模式
        if INDEX_DIMENSION != OPENAI_DIMENSION and EMBEDDING_MODE == 'openai':
            print(f"索引维度({INDEX_DIMENSION})与OpenAI({OPENAI_DIMENSION})不符，切换到自定义Embedding API")
            EMBEDDING_MODE = 'custom'
        
        print(f"FAISS索引加载完成，共 {index.ntotal} 个文档向量，维度 {INDEX_DIMENSION}")
    else:
        print(f"警告：找不到索引文件")
        print(f"Index路径: {INDEX_FILE_PATH}")
        print(f"Meta路径: {META_FILE_PATH}")
        # 创建空索引
        index = faiss.IndexFlatIP(OPENAI_DIMENSION)
        documents = []
        metadatas = []


def get_embedding(text: str) -> np.ndarray:
    """
    获取文本的向量嵌入（支持OpenAI或自定义API）
    
    Args:
        text: 输入文本
        
    Returns:
        向量嵌入numpy数组
    """
    if EMBEDDING_MODE == 'custom':
        # 使用 embedding.py 中的自定义 Embedding API
        try:
            embedding = local_get_embedding(text)
        except Exception as e:
            raise ValueError(f"自定义Embedding API失败: {str(e)}")
    else:
        # 使用OpenAI API
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=text
        )
        embedding = np.array(response.data[0].embedding, dtype=np.float32)
        # 归一化以支持余弦相似度
        embedding = embedding / np.linalg.norm(embedding)
    return embedding


def search(query: str, top_k: int = DEFAULT_TOP_K) -> list:
    """
    检索与查询最相关的文档
    
    Args:
        query: 查询文本
        top_k: 返回的结果数量
        
    Returns:
        检索结果列表
    """
    if index is None or index.ntotal == 0:
        return []
    
    # 获取查询的embedding
    query_embedding = get_embedding(query)
    query_embedding = query_embedding.reshape(1, -1)
    
    # 在FAISS索引中搜索
    k = min(top_k, index.ntotal)
    distances, indices = index.search(query_embedding, k)
    
    # 格式化结果
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < len(documents):
            results.append({
                'text': documents[idx],
                'metadata': metadatas[idx] if idx < len(metadatas) else {},
                'similarity': float(distances[0][i])
            })
    
    return results


def generate_answer(context_text: str, user_question: str) -> str:
    """
    基于检索到的上下文生成答案
    
    Args:
        context_text: 检索到的相关文档内容
        user_question: 用户问题
        
    Returns:
        生成的答案
    """
    system_prompt = """你是一个专业的AI助手。请基于提供的文档内容，用简洁精炼的语言回答用户的问题。

要求：
1. 答案必须简洁精炼，控制在150字以内
2. 直接回答核心问题，避免冗余
3. 如果文档中没有相关信息，请说明无法回答
4. 使用流畅的中文表达"""

    user_prompt = f"""基于以下文档内容，回答用户的问题：

文档内容：
{context_text}

用户问题：{user_question}

请提供简洁的答案："""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=200,
        temperature=0.3
    )
    
    return response.choices[0].message.content.strip()


# ==================== API 路由 ====================

@app.route('/api/ask', methods=['POST'])
def ask():
    """
    问答接口 - 核心RAG功能
    
    Request JSON:
        { "question": "用户的问题" }
    
    Response JSON:
        { "answer": "AI生成的回答", "success": true, "sources_count": 5 }
        或
        { "error": "错误信息", "success": false }
    """
    try:
        data = request.get_json()
        question = data.get('question', '').strip()
        
        if not question:
            return jsonify({'error': '问题不能为空', 'success': False}), 400
        
        if index is None or index.ntotal == 0:
            return jsonify({'error': 'FAISS索引未加载或为空，请先上传文档', 'success': False}), 500
        
        # 1. 从FAISS检索相关内容
        print(f"检索问题: {question}")
        search_results = search(query=question, top_k=DEFAULT_TOP_K)
        
        if not search_results:
            return jsonify({
                'answer': '抱歉，没有找到相关的文档信息来回答您的问题。',
                'success': True,
                'sources_count': 0
            })
        
        # 2. 将检索结果合并成context
        context_parts = []
        for i, r in enumerate(search_results, 1):
            context_parts.append(f"[片段 {i}] {r['text']}")
        context = "\n\n".join(context_parts)
        
        print(f"检索到 {len(search_results)} 个相关片段")
        
        # 3. 调用ChatGPT生成答案
        answer = generate_answer(context_text=context, user_question=question)
        
        return jsonify({
            'answer': answer,
            'success': True,
            'sources_count': len(search_results)
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e), 'success': False}), 500


@app.route('/api/health', methods=['GET'])
def health():
    """健康检查接口"""
    return jsonify({
        'status': 'ok',
        'index_loaded': index is not None,
        'document_count': index.ntotal if index else 0
    })


@app.route('/api/stats', methods=['GET'])
def stats():
    """获取系统统计信息"""
    return jsonify({
        'total_documents': index.ntotal if index else 0,
        'dimension': INDEX_DIMENSION if INDEX_DIMENSION else OPENAI_DIMENSION,
        'embedding_model': EMBEDDING_MODEL,
        'chat_model': CHAT_MODEL
    })


# ==================== 启动服务器 ====================

if __name__ == '__main__':
    # 初始化FAISS索引
    init_faiss()
    
    print("=" * 50)
    print("RAG API服务器启动中...")
    print("=" * 50)
    print("\nAPI端点：")
    print("  - POST /api/ask     : 问答接口（核心RAG功能）")
    print("  - GET  /api/health  : 健康检查")
    print("  - GET  /api/stats   : 统计信息")
    print("\n服务器地址: http://localhost:5003")
    print("=" * 50)
    
    app.run(host='0.0.0.0', port=5003, debug=True, use_reloader=False)
