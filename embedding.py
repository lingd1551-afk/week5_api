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
    """
    从 Embedding 服务获取文本向量
    
    Args:
        inputs: 文本列表，如 ["Hello, world!", "另一段文本"]
        
    Returns:
        向量列表，每个元素为对应文本的 embedding 向量
    """
    headers = {"Content-Type": "application/json"}
    data = {"texts": inputs}
    
    response = requests.post(EMBEDDING_URL, headers=headers, json=data, timeout=30)
    response.raise_for_status()
    
    result = response.json()
    # 支持多种响应格式
    vectors = result.get("data", {}).get("text_vectors") or result.get("text_vectors") or result.get("embeddings")
    if vectors is None:
        vectors = result if isinstance(result, list) else [result]
    return vectors


def get_embedding_vector(text: str) -> np.ndarray:
    """
    获取单个文本的向量嵌入（便于在 api.py 中调用）
    
    Args:
        text: 输入文本
        
    Returns:
        归一化后的 numpy 向量
    """
    vectors = local_embedding([text])
    embedding = np.array(vectors[0], dtype=np.float32)
    # 归一化以支持余弦相似度（FAISS 内积索引）
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    return embedding


if __name__ == "__main__":
    inputs = ["Hello, world!"]
    output = local_embedding(inputs)[0]
    print("向量维度:", len(output))
    print("前5个值:", output[:5])
