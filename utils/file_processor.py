# utils/file_processor.py
import os
import uuid
import logging
import fitz  # PyMuPDF
import docx
import chardet
import time
from pydub import AudioSegment
from pydub.silence import split_on_silence

import config
from service.xfyun_client import LfasrClient
from service.llm_service import yuyin_chain, call_qwen_model
from utils.common import log_time

logger = logging.getLogger(__name__)

# --- 文本文件读取 ---
def read_docx(file_path: str) -> str:
    logger.info(f"开始读取DOCX文件: {file_path}")
    try:
        doc = docx.Document(file_path)
        return "\n".join([para.text for para in doc.paragraphs if para.text.strip()]).strip()
    except Exception as e:
        logger.error(f"读取 Word 文件失败: {str(e)}", exc_info=True)
        return ""

def read_txt(file_path: str) -> str:
    logger.info(f"开始读取TXT文件: {file_path}")
    try:
        with open(file_path, 'rb') as f:
            raw = f.read()
            encoding = chardet.detect(raw)['encoding'] or 'utf-8'
            return raw.decode(encoding, errors='replace').strip()
    except Exception as e:
        logger.error(f"读取 TXT 文件失败: {str(e)}", exc_info=True)
        return ""

def read_pdf(file_path: str) -> str:
    logger.info(f"开始读取PDF文件: {file_path}")
    text = ""
    try:
        with fitz.open(file_path) as doc:
            for page in doc:
                text += page.get_text()
        return text.strip()
    except Exception as e:
        logger.error(f"读取 PDF 文件失败: {str(e)}", exc_info=True)
        return ""

def read_resume_file(file_path: str) -> str:
    ext = os.path.splitext(file_path)[-1].lower()
    if ext == ".pdf": return read_pdf(file_path)
    if ext == ".docx": return read_docx(file_path)
    if ext == ".txt": return read_txt(file_path)
    logger.error(f"不支持的文件格式: {file_path}")
    return ""

# --- 简历摘要 ---
def summarize_resume(filename:str, resume_text: str, model: str = "qwen-turbo") -> str:
    """
    如果简历文本过长，则调用大模型生成一份摘要。
    摘要将聚焦于评估所需要的核心信息：技能、项目经验和工作经历。
    """
    resume_len = len(resume_text)
    if resume_len <= config.RESUME_SUMMARY_THRESHOLD:
        logger.info(f"简历 '{filename}' 内容较短 (长度: {resume_len}字符)，无需生成摘要。")
        return resume_text

    logger.info(f"简历 '{filename}' 长度 ({resume_len}字符) 超过阈值，开始生成摘要...")
    start_time = time.time()
    
    summary_prompt = f"""
    请你扮演一个专业的HR助手，你的任务是为以下简历内容生成一份精炼的核心摘要。

    要求：
    1.  **聚焦核心**: 只保留与招聘评估最相关的信息，包括：
        -   核心技术栈 (例如：Python, Java, React, TensorFlow)
        -   关键项目经历 (项目名称、个人职责、使用的技术、取得的量化成果)
        -   主要工作经历 (公司、职位、时间、核心职责)
        -   教育背景 (学校、专业)
    2.  **保持简洁**: 摘要总字数应严格控制在600字以内。
    3.  **格式清晰**: 使用列表或分点来组织内容。
    4.  **保留原意**: 不要添加任何原文不存在的评价或信息。

    原始简历内容如下：
    ---
    {resume_text}
    ---

    请开始生成核心摘要：
    """

    try:
        summary = call_qwen_model(summary_prompt, model=model, temperature=0.0)
        log_time(start_time, "生成简历摘要")
        return summary
    except Exception as e:
        logger.error(f"生成简历摘要时发生错误: {e}，将使用原始简历进行评估。")
        return resume_text

# --- 音频处理 ---
def process_audio_input(filepath: str) -> str:
    """
    处理音频输入文件：预处理、转写、后处理。
    """
    base, ext = os.path.splitext(filepath)
    converted_filepath = f"{base}_{uuid.uuid4().hex[:8]}_processed.wav"
    process_target_filepath = None

    try:
        logger.info(f"Processing audio file: {filepath}")
        audio = AudioSegment.from_file(filepath)

        chunks = split_on_silence(
            audio,
            min_silence_len=700,
            silence_thresh=audio.dBFS - 16,
            keep_silence=300
        )

        if not chunks:
            logger.warning("Audio processing resulted in no audio chunks (possibly all silence).")
            return ""

        processed_audio = sum(chunks, AudioSegment.empty())
        logger.info("Audio silence removal complete.")
        
        processed_audio.set_frame_rate(16000).set_channels(1).set_sample_width(2).export(converted_filepath, format="wav")
        process_target_filepath = converted_filepath
        logger.info(f"Audio conversion successful. New file: {converted_filepath}")

        lfasr_client = LfasrClient(appid=config.APP_ID, secret_key=config.SECRET_KEY)
        recognized_text = lfasr_client.transcribe(process_target_filepath)

        if not recognized_text:
            logger.warning("Transcription returned an empty result.")
            return ""
        
        logger.info("Optimizing recognized text with LLM...")
        optimized_text = yuyin_chain.invoke({"text": recognized_text})
        return optimized_text

    except Exception as e:
        logger.error(f"An error occurred in process_audio_input: {e}", exc_info=True)
        return ""
    finally:
        if process_target_filepath and os.path.exists(process_target_filepath):
            try:
                os.remove(process_target_filepath)
                logger.info(f"Removed temporary audio file: {process_target_filepath}")
            except OSError as e:
                logger.warning(f"Failed to remove temporary file {process_target_filepath}: {e}")
