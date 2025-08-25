# core/evaluation_engine.py
import re
import json
import logging
from typing import List, Dict, Tuple
from langchain_core.tools import tool

from config import DEFAULT_SCORING_CRITERIA
from service.llm_service import call_qwen_model
from utils.common import extract_json_from_text

logger = logging.getLogger(__name__)

def process_scoring_details(model_output: dict, scoring_criteria: List[Dict]) -> dict:
    """
    根据用户自定义的评分标准和权重，处理模型返回的评分详情。
    """
    model_scores = {detail.get("item"): detail for detail in model_output.get("scoring_details", [])}
    
    base_score = 0.0
    penalty_total = 0
    
    final_scoring_details = []
    reason_parts = []
    calculation_base_score_parts = []
    calculation_penalty_parts = []

    for criterion in scoring_criteria:
        item_name = criterion.get("item")
        weight = criterion.get("weight")

        if not item_name:
            continue

        min_s, max_s = criterion["min_score"], criterion["max_score"]

        model_score_detail = model_scores.get(item_name, {})
        try:
            actual_score = int(model_score_detail.get("score", 0))
        except (ValueError, TypeError):
            actual_score = 0
        
        justification = model_score_detail.get("justification", "模型未提供此项评分的理由。")

        if item_name == "职业稳定性":
            try:
                found_gaps = re.findall(r'(\d+)\s*个月', justification)
                has_long_gap = any(int(gap) > 6 for gap in found_gaps)
                if has_long_gap and actual_score >= 0:
                    logger.warning(f"LLM未能正确惩罚一个大于6个月的职业空窗期。 原始分数: {actual_score}, 修正后分数: -5。")
                    actual_score = -5
                    justification += "\n[后端修正：检测到大于6个月的空窗期，但模型未给出负分，已自动修正为-5分。]"
            except Exception as e:
                logger.error(f"解析'职业稳定性'的justification时出错: {e}")

        actual_score = max(min_s, min(max_s, actual_score))
        
        final_scoring_details.append({
            "item": item_name,
            "score": actual_score,
            "justification": justification
        })

        if weight is not None and weight > 0:
            reason_parts.append(f"{item_name}(权重{weight}%): {actual_score}分")
            if (max_s - min_s) != 0:
                normalized_score = ((actual_score - min_s) / (max_s - min_s)) * 100
            else:
                normalized_score = 50.0
            base_score += normalized_score * (weight / 100.0)
            calculation_base_score_parts.append(f"({normalized_score:.1f}*{weight}%)")
        else:
            reason_parts.append(f"{item_name}: {actual_score}分")
            penalty_total += actual_score
            if actual_score != 0:
                calculation_penalty_parts.append(f"({actual_score})")

    final_score = max(0, min(100, round(base_score + penalty_total)))

    reason_string = " | ".join(reason_parts)
    base_score_calc_str = " + ".join(calculation_base_score_parts)
    full_calculation_process = f"基础分计算 (归一化加权): {base_score_calc_str} = {base_score:.1f}分"
    
    if calculation_penalty_parts:
        penalty_calc_str = " + ".join(calculation_penalty_parts)
        full_calculation_process += f"\n总扣分计算: {penalty_calc_str} = {penalty_total}分"
    
    full_calculation_process += f"\n最终得分: {base_score:.1f} + ({penalty_total}) = {final_score}分"

    model_output["score"] = final_score
    model_output["reason"] = f"评分细则: {reason_string}\n总分计算过程:\n{full_calculation_process}"
    model_output["scoring_details"] = final_scoring_details
    
    return model_output

@tool
def evaluate_resume_match(user_input: str) -> str:
    """
    接收包含简历信息和自定义评分标准的字符串，动态生成评估Prompt。
    """
    criteria_match = re.search(r'自定义评分标准:\n---\n(.*?)\n---', user_input, re.DOTALL)
    scoring_criteria = DEFAULT_SCORING_CRITERIA
    if criteria_match:
        try:
            criteria_json_str = criteria_match.group(1).strip()
            scoring_criteria = json.loads(criteria_json_str)
            logger.info("成功解析并应用了用户自定义的评分标准来生成Prompt。")
        except json.JSONDecodeError:
            logger.warning("解析自定义评分标准失败，将使用默认标准。")
    else:
        logger.info("未提供自定义评分标准，使用默认标准。")

    scoring_items_prompt = ""
    item_names = []
    for criterion in scoring_criteria:
        item_name = criterion.get("item")
        prompt_details = criterion.get("prompt_details")
        if item_name and prompt_details:
            scoring_items_prompt += prompt_details + "\n"
            item_names.append(item_name)
    
    if not scoring_items_prompt:
        return "错误：未提供任何有效的评分项。"

    prompt = f"""
    你将扮演一个以数据为核心、对细节极度苛刻、对规则遵循度要求100%的首席AI招聘分析师。你的任务是对一份简历进行结构化评估。
    **警告：这是一个自动化流程的一部分，你的输出将被直接解析。任何偏离指令的行为都将导致整个流程失败。**

    --- 提供的全部信息 ---
    {user_input}
    --- 信息结束 ---

    请严格遵循以下多步骤指令，不得有任何偏差：

    ### 第一步：内部思考过程 (Chain of Thought)
    在你生成最终的JSON输出之前，你【必须】在内部执行以下思考过程（你不需要输出这部分思考）：
    1.  **逐项分析**：依次阅读下面“自定义评分项”中的每一个标准。
    2.  **寻找证据**：对于每一个标准，通读简历全文，定位所有相关的原文片段作为打分证据。
    3.  **形成判断**：根据评分细则和找到的证据，为该项形成一个初步的打分理由和分数。
    4.  **严格循证**：特别是对于“内容真实性”和“职业稳定性”等有严格审查逻辑的项，必须严格按照其内部算法或审查点进行判断。
    5.  **循环往复**：对所有被要求的评分项重复以上步骤。
    6.  **撰写摘要**：在完成所有单项评分后，综合所有判断，撰写优势、劣势和匹配度分析。

    ### 第二步：自定义评分项 (Custom Scoring Items)
    在完成内部思考后，你【必须】根据思考结果，对以下【明确指定的评分项】进行打分。

    {scoring_items_prompt}

    ### 第三步：最终输出格式
    你的最终回答【必须】是，且只能是一个严格的、不含任何注释或解释性文字的JSON对象。

    **【输出约束】**:
    1.  **禁止计算总分**: 你不需要计算总分，后端会自动计算。
    2.  **项目数量精确**: `scoring_details` 数组中【必须正好包含】以下 {len(item_names)} 个评分项：{', '.join(f'"{name}"' for name in item_names)}。
    3.  **字数要求**:
        - `advantages`: 优势描述，聚焦于获得高分的点。**严格控制在100-200字**。
        - `disadvantages`: 缺陷描述，聚焦于导致失分的点。**严格控制在100-200字**。
        - `matchanalysis`: 岗位匹配度分析，给出综合性的结论（从专业技能、工作经验、综合素质三方面）。**严格控制在300-500字**。

    ### 第四步：最终自我审查 (Self-Correction)
    在你输出JSON前的最后一刻，你【必须】进行一次自我审查：
    -   **语法检查**: 你的输出是100%语法正确的JSON吗？所有该有的逗号都有吗？
    -   **完整性检查**: `scoring_details` 里的所有项目都提供了吗？数量对吗？
    -   **范围检查**: 每个`score`值都在其评分标准定义的`min_score`和`max_score`之间吗？

    只有在以上所有检查都通过后，才生成你的最终JSON输出。

    ```json
    {{
        "scoring_details": [
            {{
                "item": "<评分项名称>",
                "score": <整数分数>,
                "justification": "简短但具体的打分依据，最好能引用简历原文关键词。"
            }}
        ],
        "advantages": "...",
        "disadvantages": "...",
        "matchanalysis": "..."
    }}
    """
    return prompt

@tool
def generate_interview_plan(resume: str, job_description: str, rag_context: str = '') -> Dict:
    """
    根据简历和岗位职责生成定制化的面试题、参考答案和面试流程。
    """
    logger.info("开始生成面试计划")
    prompt = f"""
    你是一位顶级的技术面试官，正在为一场针对特定岗位的面试做准备。你的任务是根据候选人的简历、岗位职责（JD）以及公司提供的内部技术栈和方法论（背景知识），设计出一套高度定制化、专业且深刻的面试方案。

    你的输出必须是且只能是一个严格的JSON对象，不包含任何额外的解释或Markdown格式。

    ---
    ### 核心指令

    1.  **优先融合背景知识 (若有)**: 如果提供了【背景知识】，你的提问和回答应优先深度融合其中的技术点和方法论，像一个内部专家那样自然地提问。
        **如果未提供【背景知识】，则请完全基于【岗位职责】和【候选人简历】进行深度分析和提问。**
    2.  **绝对的JSON格式**: 输出必须是完整的、可直接解析的JSON。

    ---
    ### 输入信息

    **1. 公司内部技术与方法论 (背景知识):**
    ```
    {rag_context}
    ```
    **(注意：此部分可能为空。如果为空，请忽略此项，专注于岗位职责和简历。)

    **2. 岗位职责 (JD):**
    ```
    {job_description}
    ```

    **3. 候选人简历:**
    ```
    {resume}
    ```

    ---
    ### 任务：生成面试方案

    请根据以上输入信息，完成以下两部分内容，并严格按照指定的JSON结构输出。

    #### 第一部分: 定制化面试题 (3道)
    -   设计3道问题。
    -   **提问方式**: **如果提供了【背景知识】**，每个问题都应巧妙地将其中的技术点（例如，某个特定的框架、算法或架构设计原则）与【候选人简历】中的项目经历联系起来。**如果未提供**，则问题应深度挖掘简历中的项目细节，并与【岗位职责】的要求紧密对齐。
    -   **【关键要求】**: **当有背景知识时**，问题的核心深度应源于此。**当没有背景知识时**，问题的核心深度则应体现在对候选人技术栈与岗位要求匹配度的深层追问上，考察其知识的深度和广度。
    -   **参考答案**: 为每个问题提供一个专家级的参考答案。答案不仅要正确，**如果提供了背景知识**，答案还应体现其中倡导的最佳实践或技术细节。

    #### 第二部分: 面试流程 (5个环节)
    -   设计一个总时长约60分钟的5环面试流程。
    -   每个环节需明确其目的，并说明面试官的评估重点（**如果提供了背景知识，请说明如何运用其中的观点进行评估**）。

    ---
    ### 输出JSON结构

    ```json
    {{
        "interview_questions": [
            {{
                "question": "...",
                "answer": "..."
            }}
        ],
        "interview_process": [
            {{
                "stage": "...",
                "purpose": "...",
                "duration": "...",
                "interviewer": "..."
            }}
        ]
    }}
    ```
    """
    result_text = call_qwen_model(prompt, temperature=0.1)
    return extract_json_from_text(result_text)

# 【核心改动1】: 新增直接评估函数
def get_resume_evaluation_directly(job_description: str, resume_text: str, rag_context: str, scoring_criteria: List[Dict]) -> Tuple[Dict, List[Dict]]:
    """
    直接获取简历评估结果，不通过Agent。
    步骤1：调用工具函数生成详细的评估指令(Prompt)。
    步骤2：直接用该指令调用大模型获取JSON结果。
    """
    try:
        criteria_str = json.dumps(scoring_criteria, ensure_ascii=False)
        
        full_input_for_prompt_generation = (
            f"自定义评分标准:\n---\n{criteria_str}\n---\n\n"
            f"背景知识补充：\n---\n{rag_context or '无'}\n---\n\n"
            f"岗位职责：\n---\n{job_description}\n---\n\n"
            f"简历内容：\n---\n{resume_text}\n---"
        )
        
        # 步骤1: 直接调用函数生成最终的评估指令
        final_prompt = evaluate_resume_match.func(full_input_for_prompt_generation)

        if "错误：" in final_prompt:
             logger.error(f"生成评估指令失败: {final_prompt}")
             return {"error": final_prompt}, scoring_criteria

        # 步骤2: 直接调用大模型执行该指令
        logger.info("已生成最终评估指令，正在直接调用大模型获取评估结果...")
        model_output_str = call_qwen_model(final_prompt, temperature=0.5)
        
        result_data = extract_json_from_text(model_output_str)

        if "error" in result_data:
            logger.error(f"解析大模型最终输出JSON失败: {result_data.get('original_text')}")
            return {"error": "解析大模型输出失败"}, scoring_criteria
            
        return result_data, scoring_criteria

    except Exception as e:
        logger.error(f"直接评估简历时发生异常: {str(e)}", exc_info=True)
        return {"error": f"评估时发生严重错误: {str(e)}"}, scoring_criteria
