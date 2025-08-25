# core/interview_manager.py
import os
import json
import uuid
import time
import threading
import shutil
import logging
from langchain_core.tools import tool
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

import config
from clients import redis_client, interview_llm_client
from service.tts_service import text_to_speech
from service.llm_service import score_user_answer, generate_interview_summary
from utils.file_processor import process_audio_input

logger = logging.getLogger(__name__)

class InterviewSession:
    def __init__(self, session_id, questions, resume_details=None):
        self.session_id = session_id
        self.questions = questions
        self.current_question_index = 0
        self.interview_records = []
        self.resume_details = resume_details if resume_details else {}
        self.is_active = True
    def get_current_question(self):
        return self.questions[self.current_question_index] if self.is_active and 0 <= self.current_question_index < len(self.questions) else None
    def record_answer(self, question_id, user_answer):
        target_q = next((q for q in self.questions if q.get('question_id') == question_id), None)
        if not target_q: return None, "无效的问题ID", None, None
        if any(r['question_id'] == question_id for r in self.interview_records): return None, "该问题已被回答", None, None
        score, reason = score_user_answer(target_q.get('answer', ''), user_answer)
        self.interview_records.append({"question_id": question_id, "question": target_q['question'], "user_answer": user_answer, "score": score, "feedback": reason})
        return target_q['question'], None, score, reason
    def get_summary(self):
        if not self.interview_records: return 0, []
        avg_score = round(sum(r['score'] for r in self.interview_records) / len(self.interview_records), 2)
        return avg_score, self.interview_records

class AIInterviewerManager:
    def __init__(self): self.sessions = {}
    def start_new_session(self, interview_set_id):
        if not redis_client: return None, "数据库服务不可用"
        
        questions_key = f"interview_set:{interview_set_id}"
        details_key = f"resume_details:{interview_set_id}"
        
        questions_json, resume_details_json = redis_client.mget(questions_key, details_key)

        if not questions_json: return None, f"未找到ID为 {interview_set_id} 的面试题组"
        
        try:
            questions = json.loads(questions_json)
            
            resume_details = {}
            if resume_details_json:
                resume_details = json.loads(resume_details_json)
                logger.info(f"成功加载关联的简历评估详情")
            
            for q in questions: q['question_id'] = q.get('question_id') or str(uuid.uuid4())
            session_id = str(uuid.uuid4())
            
            session = InterviewSession(session_id, questions, resume_details=resume_details)
            
            self.sessions[session_id] = session
            return session, None
        except (json.JSONDecodeError, ValueError, TypeError) as e: 
            logger.error(f"解析面试数据失败: {e}")
            return None, "面试题或简历详情数据解析失败"
    def get_session(self, session_id): return self.sessions.get(session_id)
    def end_session(self, session_id):
        if session_id in self.sessions: del self.sessions[session_id]; return True
        return False


interviewer_manager = AIInterviewerManager()

# --- 面试工具定义 ---
@tool
def start_interview_tool(interview_set_id: str) -> str:
    """当用户想要开始一场新的面试时调用此工具。返回包含会话ID、欢迎语和第一个问题的JSON字符串。"""
    session, error_message = interviewer_manager.start_new_session(interview_set_id)
    if error_message: return json.dumps({'status': 'error', 'message': error_message}, ensure_ascii=False)
    
    session_output_dir = os.path.join(config.app_config.AUDIO_OUTPUT_FOLDER, session.session_id)
    os.makedirs(session_output_dir, exist_ok=True)
    first_q = session.get_current_question()
    if not first_q: return json.dumps({'status': 'error', 'message': '面试题组为空'}, ensure_ascii=False)

    combined_text = f"欢迎参加本次AI面试。我是您的AI面试官。现在，让我们开始第一个问题：{first_q['question']}"
    audio_filename = f'q_{session.current_question_index}.mp3'
    audio_filepath = os.path.join(session_output_dir, audio_filename)
    text_to_speech(combined_text, audio_filepath)
    
    response_data = {
        'status': 'success',
        'message': '面试已成功开始，这是第一个问题。',
        'session_id': session.session_id,
        'question': first_q['question'], 
        'question_id': first_q.get('question_id'), 
        'audio_url': f'output_audio/{session.session_id}/{audio_filename}',
        'current_question_index': 0, 
        'total_questions': len(session.questions)
    }
    
    session.current_question_index += 1
    return json.dumps(response_data, ensure_ascii=False)

@tool
def process_user_answer_tool(session_id: str, question_id: str, audio_filepath: str) -> str:
    """处理用户回答，返回下一个问题或总结。"""
    session = interviewer_manager.get_session(session_id)
    if not session or not session.is_active: return json.dumps({'status': 'error', 'message': '无效的会话ID'}, ensure_ascii=False)
    try:
        user_answer = process_audio_input(audio_filepath)
        if not user_answer: return json.dumps({'status': 'error', 'message': '未能识别到有效回答。'}, ensure_ascii=False)
        _, error, _, _ = session.record_answer(question_id, user_answer)
        if error: return json.dumps({'status': 'error', 'message': error}, ensure_ascii=False)

        session_output_dir = os.path.join(config.app_config.AUDIO_OUTPUT_FOLDER, session.session_id)
        next_q = session.get_current_question()

        if not next_q:
            session.is_active = False
            avg_score, records = session.get_summary()
            summary_text = generate_interview_summary(records, avg_score)
            summary_audio_path = os.path.join(session_output_dir, 'summary.mp3')
            text_to_speech(summary_text, summary_audio_path)

            def delayed_cleanup(path_to_delete, delay_seconds=300):
                time.sleep(delay_seconds)
                if os.path.isdir(path_to_delete):
                    try:
                        shutil.rmtree(path_to_delete)
                        logger.info(f"主动清理：成功删除已完成会话的音频目录 {path_to_delete}")
                    except Exception as e:
                        logger.warning(f"主动清理失败，目录 {path_to_delete}: {e}")
            cleanup_thread = threading.Thread(target=delayed_cleanup, args=(session_output_dir,))
            cleanup_thread.daemon = True
            cleanup_thread.start()
            interviewer_manager.end_session(session_id)
            return json.dumps({'status': 'complete', 
                               'message': summary_text, 
                               'audio_url': f'output_audio/{session_id}/summary.mp3', 
                               'average_score': avg_score, 
                               'records': records}, 
                               ensure_ascii=False)
        
        combined_text = f"好的，我们进行下一个问题。{next_q['question']}"
        feedback_filename = f'q_{session.current_question_index}.mp3'
        feedback_audio_path = os.path.join(session_output_dir, feedback_filename)
        text_to_speech(combined_text, feedback_audio_path)
        
        # response = {
        #     'status': 'success',
        #     'question': next_q['question'], 
        #     'question_id': next_q.get('question_id'),
        #     'audio_url': f'output_audio/{session_id}/{feedback_filename}',
        #     'current_question_index': session.current_question_index, 
        #     'total_questions': len(session.questions)
        # }
        response = {
            'status': 'success',
            'message': '回答已收到，这是下一个问题。',
            'session_id': session.session_id,
            'question': next_q['question'], 
            'question_id': next_q.get('question_id'),
            'audio_url': f'output_audio/{session.session_id}/{feedback_filename}',
            'current_question_index': session.current_question_index, 
            'total_questions': len(session.questions)
        }
        session.current_question_index += 1
        return json.dumps(response, ensure_ascii=False)
    except Exception as e:
        logger.error(f"处理回答时发生服务器内部错误: {e}", exc_info=True)
        return json.dumps({'status': 'error', 'message': '服务器内部错误'}, ensure_ascii=False)

class AIInterviewAgent:
    def __init__(self):
        self.tools = [start_interview_tool, process_user_answer_tool]
        self.llm = interview_llm_client
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "你是一个严格的单任务工具调度器。你的职责是根据用户的单次请求，精确地选择一个且仅一个最合适的工具来执行。\n"
                "**核心规则：**\n"
                "1.  **单步执行**：在任何情况下，你都不能在一次调用中连续执行多个工具。你的任务在调用完一个工具后即告完成。\n"
                "2.  **输入分析**：\n"
                "    - 如果用户的输入明确要求“开始面试”并提供了 `interview_set_id`，你【必须】调用 `start_interview_tool`。\n"
                "    - 如果用户的输入包含 `session_id`、`question_id` 和一个 `audio_filepath`，用于“处理回答”，你【必须】调用 `process_user_answer_tool`。\n"
                "3.  **原始输出**：你的最终回答【必须】是所调用工具返回的原始、未经修改的JSON字符串，不要添加任何额外文字、解释或思考过程。"
            )),
            ("user", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        agent = create_tool_calling_agent(self.llm, self.tools, self.prompt)
        self.agent_executor = AgentExecutor(agent=agent, tools=self.tools, verbose=True, max_iterations=1, handle_parsing_errors=True, return_intermediate_steps=True )

    def invoke(self, user_input: str):
        logger.info(f"AIInterviewAgent INPUT: '{user_input}'")
        try:
            
            self.agent_executor.return_intermediate_steps = True 
            
            response = self.agent_executor.invoke({"input": user_input})
            
            if 'intermediate_steps' in response and response['intermediate_steps']:
                last_step = response['intermediate_steps'][-1]
                tool_output = last_step[1]
                
                if isinstance(tool_output, str):
                    logger.info(f"成功从 Agent 中间步骤提取工具输出: {tool_output[:200]}...")
                    return tool_output
                else:
                    logger.warning(f"工具返回了非字符串类型，将尝试JSON序列化: {type(tool_output)}")
                    return json.dumps(tool_output, ensure_ascii=False)

            logger.warning("在 Agent 响应中未找到 intermediate_steps，回退到 'output' 字段。")
            return response.get('output', '{"status": "error", "message": "Agent未能从中间步骤或输出中提取有效结果"}')

        except Exception as e:
            logger.error(f"Agent执行异常: {e}", exc_info=True)
            return json.dumps({'status': 'error', 'message': f'Agent执行时发生异常: {e}'}, ensure_ascii=False)

ai_interview_agent = AIInterviewAgent()