# config.py
import os
import logging
import yaml
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()

# --- 日志配置 ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# --- Flask 应用配置 ---
class AppConfig:
    JSON_AS_ASCII = False
    UPLOAD_FOLDER = os.getenv('UPLOAD_FOLDER', 'uploads')
    AUDIO_OUTPUT_FOLDER = os.getenv('AUDIO_OUTPUT_FOLDER', 'output_audio')
    MAX_CONTENT_LENGTH = int(os.getenv('MAX_CONTENT_LENGTH_MB', 16)) * 1024 * 1024

app_config = AppConfig()

# --- 音频清理配置 ---
AUDIO_FILE_MAX_AGE_HOURS = int(os.getenv('AUDIO_FILE_MAX_AGE_HOURS', 24))
AUDIO_CLEANUP_INTERVAL_MINUTES = int(os.getenv('AUDIO_CLEANUP_INTERVAL_MINUTES', 60))

# --- API Key 配置 ---
DASHSCOPE_API_KEY = os.getenv('DASHSCOPE_API_KEY')
APP_ID = os.getenv('APP_ID')
SECRET_KEY = os.getenv('SECRETKEY')
LFASR_HOST = 'https://raasr.xfyun.cn/v2/api'

# --- Redis 配置 ---
REDIS_HOST = os.getenv('REDIS_HOST', 'localhost')
REDIS_PORT = int(os.getenv('REDIS_PORT', 6379))
REDIS_DB = int(os.getenv('REDIS_DB', 0))
REDIS_PASSWORD = os.getenv('REDIS_PASSWORD', '123456')
REDIS_INTERVIEW_TTL = int(os.getenv('REDIS_INTERVIEW_TTL', 86400))  # 默认24小时

# --- 模型相关配置 ---
RESUME_SUMMARY_THRESHOLD = 3000

# --- 评分标准配置 ---
def load_scoring_config(file_path: str = 'scoring_config.yml'):
    """从YAML文件中加载评分配置和默认标准"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
        
        scoring_config = config_data.get('scoring_config')
        default_criteria = config_data.get('default_scoring_criteria')
        
        if not scoring_config or not default_criteria:
            raise ValueError("配置文件中缺少 'scoring_config' 或 'default_scoring_criteria' 键。")
        
        for criterion in default_criteria:
            item_name = criterion.get("item")
            if item_name in scoring_config:
                criterion.update(scoring_config[item_name])

        logger.info(f"成功从 {file_path} 加载并合并评分配置。")
        return default_criteria
    except Exception as e:
        logger.error(f"加载评分配置文件 {file_path} 失败: {e}。系统将无法进行评分。")
        return []

DEFAULT_SCORING_CRITERIA = load_scoring_config()

# --- 创建必要的文件夹 ---
os.makedirs(app_config.UPLOAD_FOLDER, exist_ok=True)
os.makedirs(app_config.AUDIO_OUTPUT_FOLDER, exist_ok=True)