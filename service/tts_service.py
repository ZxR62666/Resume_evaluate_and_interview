# services/tts_service.py
import asyncio
import edge_tts
import logging

logger = logging.getLogger(__name__)

async def async_text_to_speech(text: str, output_path: str) -> str:
    """异步将文本转换为语音并保存文件。"""
    try:
        communicate = edge_tts.Communicate(text, "zh-CN-YunyangNeural")
        await communicate.save(output_path)
        return output_path
    except Exception as e:
        logger.error(f"TTS 失败: {e}")
        return None

def text_to_speech(text: str, output_path: str) -> str:
    """同步接口，用于将文本转换为语音。"""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:  # 'RuntimeError: There is no current event loop...'
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    
    return loop.run_until_complete(async_text_to_speech(text, output_path))