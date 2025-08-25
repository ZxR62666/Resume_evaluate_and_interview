# app.py
import os
import shutil
import uuid
import json
import concurrent.futures
import threading
import time
import logging

from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

from config import app_config, DEFAULT_SCORING_CRITERIA, REDIS_INTERVIEW_TTL, AUDIO_FILE_MAX_AGE_HOURS, AUDIO_CLEANUP_INTERVAL_MINUTES
from clients import redis_client
from utils.helpers import allowed_file, load_rag_retriever, log_time
from utils.file_processor import read_resume_file, summarize_resume
from core.evaluation_engine import get_resume_evaluation_directly, generate_interview_plan, process_scoring_details
from core.interview_manager import ai_interview_agent

logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config.from_object(app_config)

# --- 后台清理任务 ---
def periodic_audio_cleanup():
    """后台清理旧音频文件的周期性任务"""
    logger.info(f"后台音频清理任务启动。每 {AUDIO_CLEANUP_INTERVAL_MINUTES} 分钟检查一次，删除超过 {AUDIO_FILE_MAX_AGE_HOURS} 小时的文件。")
    cleanup_interval_seconds = AUDIO_CLEANUP_INTERVAL_MINUTES * 60
    max_age_seconds = AUDIO_FILE_MAX_AGE_HOURS * 3600

    while True:
        try:
            time.sleep(cleanup_interval_seconds)
            logger.info("开始执行周期性音频文件清理...")
            
            output_folder = app.config['AUDIO_OUTPUT_FOLDER']
            if not os.path.isdir(output_folder):
                continue

            current_time = time.time()
            deleted_count = 0
            for session_id_dir in os.listdir(output_folder):
                dir_path = os.path.join(output_folder, session_id_dir)
                if not os.path.isdir(dir_path):
                    continue
                
                try:
                    dir_mod_time = os.path.getmtime(dir_path)
                    if (current_time - dir_mod_time) > max_age_seconds:
                        shutil.rmtree(dir_path)
                        logger.info(f"已删除旧的音频目录: {dir_path}")
                        deleted_count += 1
                except FileNotFoundError:
                    continue
                except Exception as e:
                    logger.error(f"清理目录 {dir_path} 时出错: {e}", exc_info=True)
            
            logger.info(f"周期性清理完成，共删除了 {deleted_count} 个旧目录。")

        except Exception as e:
            logger.error(f"后台清理任务发生严重错误: {e}", exc_info=True)
            time.sleep(60)

# --- API 路由 ---
@app.route('/evaluate', methods=['POST'])
def evaluate_single_resume_endpoint():
    """
    处理单份简历的评估和面试计划生成，支持通过JSON字符串自定义评分标准。
    """
    start_time = time.time()
    logger.info("收到单份简历评估请求 /evaluate")

    if 'job_description' not in request.form:
        return jsonify({"error": "请求体中缺少表单字段: job_description"}), 400
    if 'resume' not in request.files:
        return jsonify({"error": "请求体中缺少文件: resume"}), 400

    job_description = request.form['job_description']
    resume_file = request.files.get('resume')
    rag_knowledge_file = request.files.get('rag_knowledge_file')

    if not resume_file or resume_file.filename == '':
        return jsonify({"error": "必须上传一个简历文件"}), 400
        
    # --- START: 动态评分标准处理逻辑 ---
    scoring_criteria = DEFAULT_SCORING_CRITERIA
    custom_criteria_json = request.form.get('scoring_criteria')

    if custom_criteria_json:
        logger.info("检测到用户提供了自定义评分标准，开始解析...")
        try:
            custom_criteria_list = json.loads(custom_criteria_json)
            
            if not isinstance(custom_criteria_list, list):
                raise ValueError("评分标准必须是一个列表")

            positive_criteria, negative_criteria = [], []
            
            for item in custom_criteria_list:
                if not all(k in item for k in ['title', 'desc', 'type', 'min_score', 'max_score']):
                    raise ValueError(f"评分项 '{item.get('title', 'N/A')}' 缺少必要字段")
                
                internal_item = {
                    "item": item['title'],
                    "prompt_details": item['desc'],
                    "min_score": int(item['min_score']),
                    "max_score": int(item['max_score'])
                }

                if item['type'] == '增':
                    if 'weight' not in item:
                        raise ValueError(f"增分项 '{item['title']}' 必须包含 'weight' 字段")
                    internal_item['weight'] = int(item['weight'])
                    positive_criteria.append(internal_item)
                elif item['type'] == '减':
                    negative_criteria.append(internal_item)
                else:
                    raise ValueError(f"评分项 '{item['title']}' 的 type 必须是 '增' 或 '减'")
            
            total_weight = sum(c['weight'] for c in positive_criteria)
            if total_weight != 100:
                logger.warning(f"自定义【正向】评分标准的权重总和必须为100 (当前是{total_weight})，将回退使用默认标准。")
            else:
                scoring_criteria = positive_criteria + negative_criteria
                logger.info(f"成功采用用户自定义评分标准，共 {len(scoring_criteria)} 项。")
        
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            logger.error(f"解析自定义评分标准失败: {e}. 将回退使用默认标准。")
    else:
        logger.info("未提供自定义评分标准，将采用默认标准。")
    # --- END: 动态评分标准处理逻辑 ---

    temp_dir = os.path.join(app.config['UPLOAD_FOLDER'], f"eval_single_{uuid.uuid4().hex}")
    os.makedirs(temp_dir)
    logger.info(f"为本次评估创建临时目录: {temp_dir}")

    try:
        if not allowed_file(resume_file.filename):
            return jsonify({"error": "上传的简历文件格式不被支持 (需要 pdf, docx, txt)"}), 400

        safe_basename = secure_filename(os.path.splitext(resume_file.filename)[0]) or uuid.uuid4().hex
        ext = os.path.splitext(resume_file.filename)[1]
        final_safe_filename = f"{uuid.uuid4().hex[:8]}_{safe_basename}{ext}"
        temp_resume_path = os.path.join(temp_dir, final_safe_filename)
        resume_file.save(temp_resume_path)

        temp_rag_path = None
        if rag_knowledge_file and allowed_file(rag_knowledge_file.filename):
            rag_safe_basename = secure_filename(os.path.splitext(rag_knowledge_file.filename)[0]) or uuid.uuid4().hex
            rag_ext = os.path.splitext(rag_knowledge_file.filename)[1]
            rag_final_safe_filename = f"{uuid.uuid4().hex[:8]}_{rag_safe_basename}{rag_ext}"
            temp_rag_path = os.path.join(temp_dir, rag_final_safe_filename)
            rag_knowledge_file.save(temp_rag_path)
        
        rag_retriever = load_rag_retriever(knowledge_file=temp_rag_path) if temp_rag_path else None
        
        resume_text_content = read_resume_file(temp_resume_path)
        if not resume_text_content:
             return jsonify({"error": "无法读取简历内容"}), 500
        
        summarized_resume = summarize_resume(os.path.basename(temp_resume_path), resume_text_content)
        
        rag_context = ""
        if rag_retriever:
            try:
                query_text = job_description[:300] + "\n" + summarized_resume[:300]
                rag_docs = rag_retriever.invoke(query_text)
                rag_context = "\n\n".join([doc.page_content for doc in rag_docs])
            except Exception as e:
                logger.warning(f"获取RAG上下文时出错: {e}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            logger.info("提交简历评估任务...")
            
            # 【核心改动2】: 调用直接评估函数，不再使用Agent
            future_eval = executor.submit(
                get_resume_evaluation_directly,
                job_description, summarized_resume, rag_context, scoring_criteria
            )

            logger.info("提交面试计划生成任务...")
            # 【核心改动3】: 使用.func和关键字参数来调用工具
            future_plan = executor.submit(
                generate_interview_plan.func,
                resume=summarized_resume,
                job_description=job_description,
                rag_context=rag_context
            )

            logger.info("等待评估和面试计划任务完成...")
            eval_result_raw, received_criteria = future_eval.result()
            interview_result = future_plan.result()
            log_time(start_time, "评估与面试计划并行处理完成")

        final_result = {}
        if 'error' in eval_result_raw:
            final_result = eval_result_raw
        else:
            final_result = process_scoring_details(eval_result_raw, received_criteria)
        
        final_result['filename'] = resume_file.filename

        interview_set_id = None
        interview_questions = interview_result.get("interview_questions", [])
        if interview_questions and redis_client:
            try:
                for q in interview_questions:
                    if isinstance(q, dict): q['question_id'] = str(uuid.uuid4())
                interview_set_id = str(uuid.uuid4())
                
                with redis_client.pipeline() as pipe:
                    questions_key = f"interview_set:{interview_set_id}"
                    pipe.setex(questions_key, REDIS_INTERVIEW_TTL, json.dumps(interview_questions, ensure_ascii=False))
                    
                    resume_evaluation_details = {
                        "score": final_result.get('score'),
                        "advantages": final_result.get('advantages'),
                        "disadvantages": final_result.get('disadvantages'),
                        "matchanalysis": final_result.get('matchanalysis')
                    }
                    resume_evaluation_details = {k: v for k, v in resume_evaluation_details.items() if v is not None}

                    if resume_evaluation_details.get("score") is not None:
                        details_key = f"resume_details:{interview_set_id}"
                        pipe.setex(details_key, REDIS_INTERVIEW_TTL, json.dumps(resume_evaluation_details, ensure_ascii=False))
                        logger.info(f"成功将简历评估详情存入 Redis, 关联 ID: {interview_set_id}")
                    
                    pipe.execute()
            except Exception as e:
                logger.error(f"存储面试题到 Redis 失败: {e}")
        
        final_result.update({
            "interview_set_id": interview_set_id,
            "interview_questions": interview_questions,
            "interview_process": interview_result.get("interview_process", [])
        })

        return jsonify(final_result), 200

    except Exception as e:
        logger.error(f"处理单份简历过程中出错: {str(e)}", exc_info=True)
        return jsonify({"error": f"处理单份简历主流程出错: {str(e)}"}), 500
    finally:
        if os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
                logger.info(f"已清理临时评估目录: {temp_dir}")
            except Exception as e:
                logger.error(f"清理临时目录 {temp_dir} 失败: {e}")

@app.route('/start_interview', methods=['POST'])
def start_interview_route():
    data = request.get_json()
    interview_set_id = data.get('interview_set_id')
    if not interview_set_id:
        return jsonify({'status': 'error', 'message': '必须提供面试题组ID (interview_set_id)'}), 400
    prompt = f"请使用面试题组ID '{interview_set_id}' 开始一个新的面试会话。"
    result_json_str = ai_interview_agent.invoke(prompt)
    try:
        result_data = json.loads(result_json_str)
        return jsonify(result_data), (400 if result_data.get('status') == 'error' else 200)
    except json.JSONDecodeError:
        return jsonify({'status': 'error', 'message': 'Agent返回了无效的JSON格式'}), 500

@app.route('/session/<string:session_id>/process_answer', methods=['POST'])
def process_answer_route(session_id):
    if 'audio' not in request.files or 'question_id' not in request.form:
        return jsonify({'status': 'error', 'message': '请求中必须同时包含 audio 文件和 question_id'}), 400

    audio_file = request.files['audio']
    question_id = request.form['question_id']
    
    session_upload_dir = os.path.join(app.config['UPLOAD_FOLDER'], session_id)
    os.makedirs(session_upload_dir, exist_ok=True)
    filename = secure_filename(f"ans_{question_id}_{uuid.uuid4().hex[:8]}.wav")
    filepath = os.path.join(session_upload_dir, filename)
    
    try:
        audio_file.save(filepath)
        prompt = (f"请处理会话ID为 '{session_id}' 中，针对问题ID '{question_id}' 的用户回答。"
                  f"该回答的音频文件存储在服务器的 '{filepath}' 路径下。")
        result_json_str = ai_interview_agent.invoke(prompt)
        result_data = json.loads(result_json_str)
        return jsonify(result_data), (400 if result_data.get('status') == 'error' else 200)
    except Exception as e:
        logger.error(f"处理回答路由时发生严重错误: {e}", exc_info=True)
        return jsonify({'status': 'error', 'message': '服务器内部错误'}), 500
    finally:
        if os.path.exists(filepath):
            try: os.remove(filepath)
            except OSError as e: logger.warning(f"无法移除临时文件 {filepath}: {e}")

@app.route('/output_audio/<session_id>/<filename>')
def serve_audio(session_id, filename):
    if '..' in session_id or '..' in filename: return "Invalid path", 400
    directory = os.path.join(app.config['AUDIO_OUTPUT_FOLDER'], session_id)
    return send_from_directory(directory, filename)
    # ... [粘贴 serve_audio 函数的完整实现] ...

if __name__ == '__main__':
    cleanup_thread = threading.Thread(target=periodic_audio_cleanup, daemon=True)
    cleanup_thread.start()
    logger.info("启动 Flask 应用...")
    app.run(host='0.0.0.0', port=6042, debug=True)