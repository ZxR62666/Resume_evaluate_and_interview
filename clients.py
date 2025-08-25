# clients.py
import redis
from openai import OpenAI
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.chat_models import ChatTongyi
import config
import logging

logger = logging.getLogger(__name__)

# --- Redis 客户端 ---
redis_client = None
try:
    redis_client = redis.StrictRedis(
        host=config.REDIS_HOST,
        port=config.REDIS_PORT,
        db=config.REDIS_DB,
        password=config.REDIS_PASSWORD,
        decode_responses=True
    )
    redis_client.ping()
    logger.info(f"成功连接到 Redis 服务器: {config.REDIS_HOST}:{config.REDIS_PORT}")
except redis.exceptions.ConnectionError as e:
    logger.error(f"无法连接到 Redis 服务器: {e}. 面试题和会话功能将受限。")
    redis_client = None

# --- 大语言模型 (LLM) 客户端 ---
# 用于通用任务，如简历评估
llm_client = OpenAI(
    api_key=config.DASHSCOPE_API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# 用于面试交互（可能需要不同的模型或配置）
interview_llm_client = ChatTongyi(
    model_name="qwen-turbo",
    temperature=0,
    streaming=False,
    dashscope_api_key=config.DASHSCOPE_API_KEY
)

# --- 嵌入模型 ---
embeddings_client = DashScopeEmbeddings(
    model="text-embedding-v2",
    dashscope_api_key=config.DASHSCOPE_API_KEY
)