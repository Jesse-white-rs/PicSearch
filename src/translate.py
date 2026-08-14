import requests
import json
import logging

# 初始化日志记录器
LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG)

def translate_with_api(text, source_lang='zh', target_lang='en', api_key=''):
    """
    使用外部翻译 API (例如 LibreTranslate) 翻译文本
    """
    url = "http://192.168.24.6:5001/translate"  # 根据你的服务器地址调整 URL

    # 构造 JSON 请求体
    payload = {
        'q': text,
        'source': source_lang,
        'target': target_lang,
        'format': 'text',
        'alternatives': 3,  # 根据需求设置替代翻译数
        'api_key': api_key
    }

    headers = {
        "Content-Type": "application/json"  # 设置请求头为 JSON
    }

    try:
        # 发送 POST 请求，数据以 JSON 格式传输
        response = requests.post(url, data=json.dumps(payload), headers=headers)
        response.raise_for_status()  # 检查请求是否成功

        # 解析响应
        translated_text = response.json().get('translatedText')
        if translated_text:
            return translated_text
        else:
            LOGGER.error(f"API 返回为空：{response.text}")
            return text  # 如果没有翻译结果，返回原文
    except requests.exceptions.RequestException as e:
        LOGGER.error(f"翻译 API 调用失败: {str(e)}")
        return text  # 如果发生错误，返回原文

# 测试调用
translated_text = translate_with_api("我是测试")
print(translated_text)
