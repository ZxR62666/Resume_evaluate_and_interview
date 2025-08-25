# utils/helpers.py
import re
import json
import time
import logging
import os
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from clients import embeddings_client
from utils.file_processor import read_resume_file # 避免循环导入，这里假设file_processor不依赖helpers
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader
from utils.common import log_time

logger = logging.getLogger(__name__)


def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in {'pdf', 'docx', 'txt'}



def load_rag_retriever(knowledge_file: str = None, knowledge_text: str = None) -> FAISS:
    """加载RAG检索器，支持PDF、DOCX和TXT格式"""
    logger.info(f"开始初始化RAG检索器...")
    start_time = time.time()

    if not knowledge_file and not knowledge_text:
        logger.warning("未提供知识文件或知识文本")
        return None

    try:
        background_text = ""
        if knowledge_file:
            logger.info(f"从文件加载知识: {knowledge_file}")
            ext = os.path.splitext(knowledge_file)[-1].lower()
            if ext == ".pdf":
                loader = PyPDFLoader(knowledge_file)
                documents = loader.load()
                background_text = "\n\n".join([doc.page_content for doc in documents])
            elif ext == ".docx":
                loader = Docx2txtLoader(knowledge_file)
                documents = loader.load()
                background_text = "\n\n".join([doc.page_content for doc in documents])
            elif ext == ".txt":
                with open(knowledge_file, 'r', encoding='utf-8') as f:
                    background_text = f.read()
            else:
                logger.error(f"不支持的文件格式: {knowledge_file}")
                return None
        elif knowledge_text:
            logger.info("从文本加载知识")
            background_text = knowledge_text

        if not background_text.strip():
            logger.warning("知识文本为空")
            return None

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_text(background_text)
        logger.info(f"文本分割完成，共 {len(chunks)} 个chunk")
        
        vector_store = FAISS.from_texts(chunks, embedding=embeddings_client)
        logger.info("向量存储创建完成")
        log_time(start_time, "RAG检索器初始化总耗时")
        return vector_store.as_retriever()
    except Exception as e:
        logger.error(f"初始化RAG检索器失败: {str(e)}", exc_info=True)
        return None
