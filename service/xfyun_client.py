# services/xfyun_client.py
import base64
import hashlib
import hmac
import json
import os
import time
import requests
from urllib.parse import urlencode, quote
import logging
import config

logger = logging.getLogger(__name__)

class LfasrClient:
    """
    封装科大讯飞录音文件转写服务的客户端。
    采用HTTP API，通过上传文件并轮询结果的方式工作。
    """
    def __init__(self, appid, secret_key):
        if not appid or not secret_key:
            raise ValueError("APP_ID and SecretKey must be configured in .env file.")
        self.appid = appid
        self.secret_key = secret_key
        self.api_upload = '/upload'
        self.api_get_result = '/getResult'

    def get_signa(self, ts):
        """生成签名"""
        m2 = hashlib.md5()
        m2.update((self.appid + ts).encode('utf-8'))
        md5 = m2.hexdigest()
        md5 = bytes(md5, encoding='utf-8')
        signa = hmac.new(self.secret_key.encode('utf-8'), md5, hashlib.sha1).digest()
        signa = base64.b64encode(signa)
        signa = str(signa, 'utf-8')
        return signa

    def _upload(self, file_path):
        """上传音频文件，返回订单ID"""
        file_len = os.path.getsize(file_path)
        file_name = os.path.basename(file_path)
        ts = str(int(time.time()))
        signa = self.get_signa(ts)

        param_dict = {
            'appId': self.appid,
            'signa': signa,
            'ts': ts,
            "fileSize": file_len,
            "fileName": file_name,
            "duration": "200"
        }

        logger.info(f"Uploading file: {file_name}, size: {file_len} bytes")
        try:
            with open(file_path, 'rb') as f:
                data = f.read()
            
            response = requests.post(
                url=config.LFASR_HOST + self.api_upload + "?" + urlencode(param_dict),
                headers={"Content-type": "application/json"},
                data=data,
                timeout=20
            )
            response.raise_for_status()
            result = response.json()

            if result.get('code') in ('0', '000000'):
                logger.info(f"File upload successful. Order ID: {result['content']['orderId']}")
                return result['content']['orderId']
            else:
                logger.error(f"Upload failed. API response: {result}")
                return None
        except requests.exceptions.RequestException as e:
            logger.error(f"Upload request failed: {e}", exc_info=True)
            return None
        except Exception as e:
            logger.error(f"An unexpected error occurred during upload: {e}", exc_info=True)
            return None

    def _get_result(self, order_id):
        """轮询获取转写结果，并能从失败任务中恢复部分结果。"""
        ts = str(int(time.time()))
        signa = self.get_signa(ts)
        param_dict = {
            'appId': self.appid,
            'signa': signa,
            'ts': ts,
            'orderId': order_id,
            'resultType': "transfer,predict"
        }

        max_retries = 30
        for i in range(max_retries):
            try:
                logger.info(f"Querying result for order ID {order_id}, attempt {i+1}/{max_retries}")
                response = requests.post(
                    url=config.LFASR_HOST + self.api_get_result + "?" + urlencode(param_dict),
                    headers={"Content-type": "application/json"},
                    timeout=10
                )
                response.raise_for_status()
                result = response.json()

                if result.get('code') not in ('0', '000000'):
                    logger.error(f"Get result failed. API response: {result}")
                    return None

                order_info = result.get('content', {}).get('orderInfo', {})
                status = order_info.get('status')
                order_result_str = result.get('content', {}).get('orderResult')

                def parse_complex_result(result_string):
                    if not result_string:
                        return ""
                    try:
                        full_text = []
                        data = json.loads(result_string)
                        
                        lattice = data.get('lattice', [])
                        if not lattice: return ""
                        
                        if 'onebest' in lattice[0]:
                            return "".join([item.get('onebest', '') for item in lattice])
                        elif 'json_1best' in lattice[0]:
                            for segment in lattice:
                                json_1best_str = segment.get('json_1best')
                                if not json_1best_str: continue
                                
                                segment_data = json.loads(json_1best_str)
                                rt_list = segment_data.get('st', {}).get('rt', [])
                                for rt_item in rt_list:
                                    ws_list = rt_item.get('ws', [])
                                    for ws_item in ws_list:
                                        cw_list = ws_item.get('cw', [])
                                        for cw_item in cw_list:
                                            full_text.append(cw_item.get('w', ''))
                            return "".join(full_text)
                        
                        return ""
                    except (json.JSONDecodeError, TypeError, KeyError) as e:
                        logger.error(f"Error parsing orderResult: {e}. Original string: {result_string[:200]}...")
                        return ""

                if status == 4:
                    logger.info(f"Transcription successful for order ID {order_id}.")
                    return parse_complex_result(order_result_str)
                elif status == -1:
                    logger.warning(f"Transcription task failed for order ID {order_id}. Reason: {order_info.get('failType')}. Attempting to recover partial text.")
                    recovered_text = parse_complex_result(order_result_str)
                    if recovered_text:
                        logger.info(f"Successfully recovered partial text from failed task: '{recovered_text[:150]}...'")
                        return recovered_text
                    else:
                        logger.error("Task failed and no partial text could be recovered.")
                        return None
                else:
                    logger.info(f"Task status is {status}. Waiting...")
                    time.sleep(5)
            except requests.exceptions.RequestException as e:
                 logger.error(f"Get result request failed: {e}", exc_info=True)
                 time.sleep(5)
            except Exception as e:
                logger.error(f"An unexpected error occurred while getting result: {e}", exc_info=True)
                return None
        
        logger.error(f"Transcription timed out for order ID {order_id} after {max_retries} retries.")
        return None

    def transcribe(self, file_path):
        """
        执行完整的转写流程：上传文件 -> 获取订单ID -> 轮询结果 -> 返回文本。
        """
        order_id = self._upload(file_path)
        if not order_id:
            return None
        return self._get_result(order_id)
