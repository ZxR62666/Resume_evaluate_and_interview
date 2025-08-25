# services/llm_service.py
import re
import logging
import time
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from clients import llm_client, interview_llm_client
from utils.common import log_time

logger = logging.getLogger(__name__)

def call_qwen_model(prompt: str, model: str = "qwen-turbo", temperature: float = 0.1) -> str:
    """调用Qwen模型获取响应"""
    logger.info(f"调用Qwen模型，模型: {model}, 温度系数: {temperature}")
    start_time = time.time()
    try:
        completion = llm_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "你是一个专业的AI助手。"},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            extra_body={"enable_thinking": False}
        )
        response = completion.choices[0].message.content
        log_time(start_time, "模型调用")
        return response
    except Exception as e:
        logger.error(f"模型调用失败: {str(e)}", exc_info=True)
        return ""

# 语音识别结果优化链
yuyin_prompt = PromptTemplate.from_template("请从以下语音识别结果中提取有效内容，去除重复和中间结果，使其流畅通顺：\n{text}\n\n只需返回最终的有效内容，不要包含任何解释或多余的文字。")
yuyin_chain = yuyin_prompt | interview_llm_client | StrOutputParser()


def score_user_answer(standard_answer: str, user_answer: str) -> tuple:
    if not user_answer.strip(): return 0, "回答内容为空"
    score_prompt = f"""你是一个宽容但专业的 AI 面试官，请根据以下要求对用户的回答进行评分：

    1. 比较用户回答与标准答案之间的**关键词匹配度**，允许出现文字识别的错误或顺序不同；
    2. 忽略细微语病、语序错误或口语化表达，只关注是否传达出**核心意思**；
    3. 评分标准：
    - 内容匹配度（60%）：回答中是否包含或表达出标准答案的关键点
    - 表述清晰度（20%）：是否条理清晰、语言通顺（即使略有语音识别问题）
    - 表达积极性（10%）：是否有主动思考或正面情绪
    - 语言丰富度（10%）：是否有一定扩展或细节说明

    请返回如下格式：
    分数: [0~100 之间的整数]
    理由: [一句话总结评分理由，不要提及“文字识别错误”之类内容]

    标准答案: {standard_answer}
    用户回答: {user_answer}

    请你在宽容的前提下，给出评分和理由：
    """
    try:
        response = interview_llm_client.invoke(score_prompt).content.strip()
        score_match = re.search(r'(?:分数|评分)\s*[:：\s]*(\d+)', response)
        reason_match = re.search(r'(?:理由)\s*[:：\s]*(.+)', response)
        score = int(score_match.group(1)) if score_match else 60
        reason = reason_match.group(1).strip() if reason_match else "根据回答内容综合评分"
        return max(0, min(100, score)), reason
    except Exception as e:
        logger.error(f"评分异常: {e}"); return 60, "评分系统异常，默认给分"
  
def generate_interview_summary(records: list, average_score: float) -> str:
    if not records: return "面试没有有效记录，无法生成总结。"
    history_str = "\n".join([f"问题 {i+1}: {r['question']}\n回答: {r['user_answer']}\n得分: {r['score']}\n" for i, r in enumerate(records)])
    summary_prompt = f"""
    你是一位经验丰富、友善的AI面试辅导官。请根据以下完整的面试记录，为面试者生成一段综合性的总结反馈。

    **评分标准：面试满分为100分。低于60分视为与岗位要求有较大差距；60-79分视为基本符合岗位要求；80分及以上视为表现优秀。**

    要求：
    1. 语气专业、客观，同时保持建设性。
    2. 基于**评分标准**和整体表现（平均分：{average_score}），对面试者的能力水平进行精准定位。
    3. 指出面试者表现出的优点（如果确实存在）。
    4. 提出1-2个具体的、可操作的【改进建议】，这应该是反馈的重点。
    5. 总结应自然流畅，总长度在150字左右。
    6. 直接返回最终的总结内容，不要包含多余的文字。
    7. 总结的最开始要先说明面试者的平均分{average_score}。
    8. 根据**评分标准**，给出一个明确、客观的定性结论（例如：“...你的能力与本岗位要求存在一定差距”或“...你的能力基本符合本岗位要求”）。
    9. 最后，根据面试者的表现给予恰当的鼓励或学习建议。

    完整的面试记录如下：
    {history_str}

    请根据以上要求，开始你的总结：
    """
    try:
        return interview_llm_client.invoke(summary_prompt).content.strip()
    except:
        return f"面试已全部完成，您的平均得分为 {average_score} 分。感谢您的参与！"
