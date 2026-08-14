import clip
import jieba
from PIL import Image
from logs import LOGGER
from translate import translate_with_api

# 加载 CLIP 模型
model_name = "ViT-B/32"
clip_model, preprocess = clip.load(model_name)
clip_model.eval()

# # 加载中文到英文的字典
# def load_dict(file_path):
#     dictionary = {}
#     with open(file_path, 'r', encoding='utf-8') as file:
#         lines = file.readlines()
#         for line in lines:
#             # 跳过空行和注释行
#             if line.strip() == '' or line.startswith('#'):
#                 continue
#             # 解析字典文件中的每一行
#             line = line.strip()
#             # 移除末尾的斜杠
#             if line.endswith('/'):
#                 line = line.rstrip('/')
#             parts = line.split('/')
#             if len(parts) > 1:
#                 # 提取汉字部分（繁体字 简体字 [拼音]）
#                 chinese_part = parts[0].strip()
#                 english_translation = parts[1].strip()
#                 # 分离繁体字和简体字
#                 chinese_part = chinese_part.split('[')[0].strip()
#                 chinese_words = chinese_part.split()

#                 # 如果只有一个词，就只有一个中文词
#                 if len(chinese_words) == 1:
#                     dictionary[chinese_words[0]] = english_translation
#                 # 如果有两个词，分别是繁体字和简体字
#                 elif len(chinese_words) == 2:
#                     dictionary[chinese_words[0]] = english_translation  # 繁体字
#                     dictionary[chinese_words[1]] = english_translation  # 简体字

#     return dictionary

# # 加载字典
# dictionary = load_dict('cedict/cedict_ts.u8')

# 根据字典翻译文本
# def translate_with_dict(text, dictionary):
#     # 中文分词
#     translated_words = []
#     words = jieba.cut(text)
#     for word in words:
#         found_translation = False
#         # 尝试匹配最长的翻译
#         for length in range(len(word), 0, -1):
#             sub_word = word[:length]
#             if sub_word in dictionary:
#                 translated_words.append(dictionary[sub_word])
#                 found_translation = True
#                 break
#         if not found_translation:
#             translated_words.append(word)  # 保持原词
#     return ' '.join(translated_words)

def encode_image(image_path):
    # 图像处理并获取特征
    image = preprocess(Image.open(image_path)).unsqueeze(0)
    image_features = clip_model.encode_image(image)
    image_features /= image_features.norm(dim=-1, keepdim=True)
    return image_features.squeeze().tolist()

def get_text_embedding(text):
    # 翻译文本
    translated_text = translate_with_api(text)
    # 输出翻译结果
    LOGGER.debug(f"-----翻译后的搜索文字: {translated_text}-----")
    # 将翻译后的文本传给 CLIP 模型获取文本特征
    text_tokens = clip.tokenize(translated_text)
    text_features = clip_model.encode_text(text_tokens)
    text_features /= text_features.norm(dim=-1, keepdim=True)
    return text_features.squeeze().tolist()
