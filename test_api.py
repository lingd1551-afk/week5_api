"""
测试 API 服务器的 Python 脚本
Usage: python test_api.py

测试步骤：
1. 先启动API服务器: python api.py
2. 运行此测试脚本: python test_api.py
"""

import requests
import json

# API 配置（使用 5003 端口）
API_BASE_URL = "http://localhost:5003"
API_ASK_URL = f"{API_BASE_URL}/api/ask"
API_HEALTH_URL = f"{API_BASE_URL}/api/health"
API_STATS_URL = f"{API_BASE_URL}/api/stats"


def test_health() -> dict:
    """测试健康检查接口"""
    try:
        response = requests.get(API_HEALTH_URL)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "无法连接到API服务器", "status": "failed"}
    except requests.exceptions.RequestException as e:
        return {"error": str(e), "status": "failed"}


def test_stats() -> dict:
    """测试统计信息接口"""
    try:
        response = requests.get(API_STATS_URL)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "无法连接到API服务器"}
    except requests.exceptions.RequestException as e:
        return {"error": str(e)}


def test_ask(question: str) -> dict:
    """
    向API发送问题并获取回答
    
    Args:
        question: 用户问题
    
    Returns:
        API响应的JSON数据
    """
    headers = {
        "Content-Type": "application/json"
    }
    
    payload = {
        "question": question
    }
    
    try:
        response = requests.post(API_ASK_URL, headers=headers, json=payload)
        if response.status_code != 200:
            try:
                err_detail = response.json()
                err_msg = err_detail.get('error', response.text)
            except Exception:
                err_msg = response.text or f"HTTP {response.status_code}"
            return {"error": err_msg, "success": False}
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "无法连接到API服务器，请确保已启动: python api.py", "success": False}
    except requests.exceptions.RequestException as e:
        err_msg = str(e)
        if hasattr(e, 'response') and e.response is not None:
            try:
                err_detail = e.response.json()
                err_msg = err_detail.get('error', err_msg)
            except Exception:
                pass
        return {"error": err_msg, "success": False}


def main():
    print("=" * 60)
    print("Week 5 API 测试")
    print("=" * 60)
    
    # 1. 测试健康检查
    print("\n[1] 测试健康检查接口 (GET /api/health)")
    print("-" * 40)
    health_result = test_health()
    print(f"响应: {json.dumps(health_result, ensure_ascii=False, indent=2)}")
    
    if health_result.get("status") != "ok":
        print("\n❌ API服务器未运行，请先启动: python api.py")
        return
    
    # 2. 测试统计信息
    print("\n[2] 测试统计信息接口 (GET /api/stats)")
    print("-" * 40)
    stats_result = test_stats()
    print(f"响应: {json.dumps(stats_result, ensure_ascii=False, indent=2)}")
    
    # 3. 测试问答接口
    print("\n[3] 测试问答接口 (POST /api/ask)")
    print("-" * 40)
    
    # 测试问题列表
    test_questions = [
        "请介绍一下文档的主要内容",
        "有哪些关键信息？",
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n问题 {i}: {question}")
        print("-" * 30)
        
        result = test_ask(question)
        
        if result.get("success"):
            print(f"✅ 成功!")
            print(f"回答: {result.get('answer', 'N/A')}")
            print(f"检索片段数: {result.get('sources_count', 'N/A')}")
        else:
            print(f"❌ 失败!")
            print(f"错误: {result.get('error', '未知错误')}")
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
