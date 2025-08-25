# utils/helpers.py
import re
import json
import time
import logging


logger = logging.getLogger(__name__)

def log_time(start_time: float, operation_name: str):
    """记录操作耗时"""
    elapsed = time.time() - start_time
    logger.info(f"{operation_name} 耗时: {elapsed:.3f}秒")
    return elapsed

def extract_json_from_text(text: str) -> dict:
    """从文本中提取JSON内容并尝试修复常见问题"""
    if not text:
        return {"error": "空响应"}
    json_match = re.search(r'\{[\s\S]*\}', text)
    result_text = json_match.group(0) if json_match else text
    try:
        return json.loads(result_text)
    except json.JSONDecodeError:
        try:
            fixed = result_text.replace("'", '"')
            fixed = re.sub(r',\s*}', '}', fixed)
            fixed = re.sub(r',\s*]', ']', fixed)
            fixed = re.sub(r'([{,]\s*)(\w+)(\s*:)', r'\1"\2"\3', fixed)
            return json.loads(fixed)
        except Exception as e:
            return {"error": "无法解析大模型输出", "original_text": text[:200] + "..."}