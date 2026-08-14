import sys
from config import DEFAULT_TABLE
from logs import LOGGER
from milvus_helpers import MilvusHelper
from mysql_helpers import MySQLHelper
from encode import Resnet50
from fastapi import HTTPException
from text_encode import get_text_embedding, encode_image

# 图像搜索 by pic 
def do_search(table_name: str, img_path: str, top_k: int, model: Resnet50, milvus_client: MilvusHelper, mysql_cli: MySQLHelper):
    try:
        milvus_client.test_connection()
        if not table_name:
            table_name = DEFAULT_TABLE
        # 如果数据库中没有该表，返回空结果
        if not milvus_client.has_collection(table_name):
            return [], [], []
        
        feat = model.resnet50_extract_feat(img_path)
        vectors = milvus_client.search_vectors(table_name, [feat], top_k)
        vids = [str(x.id) for x in vectors[0]]
        #paths = mysql_cli.search_by_milvus_ids(vids, table_name)
        distances = [x.distance for x in vectors[0]]
        return distances, vids
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during search: {str(e)}")

# 文本搜索 by text
def do_search_by_text(table_name: str, query_text: str, top_k: int, milvus_client: MilvusHelper, mysql_cli: MySQLHelper):
    try:
        if not table_name:
            table_name = DEFAULT_TABLE
        # 如果数据库中没有该表，返回空结果
        if not milvus_client.has_collection(table_name):
            return [], [], []
        
        # 1. 获取文本特征向量
        text_feat = get_text_embedding(query_text)
        # 2. 在Milvus中进行搜索
        vectors = milvus_client.search_vectors(table_name, [text_feat], top_k)
        vids = [str(x.id) for x in vectors[0]]
        
        # 3. 获取与文本相似的图像距离
        distances = [x.distance for x in vectors[0]]
        
        # 这里假设你有一个方法从MySQL中获取相关图像信息（如路径、描述等）
        # 如果你有这个需求，可以取消注释下面的代码
        # paths = mysql_cli.search_by_milvus_ids(vids, table_name)
        return distances, vids
    
    except Exception as e:
        LOGGER.error(f"Error during text search: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error during text search: {str(e)}")

def do_search_syh(table_name: str, img_path: str, top_k: int, model: Resnet50, milvus_client: MilvusHelper, mysql_cli: MySQLHelper):
    milvus_client.test_connection()
    try:
        if not table_name:
            table_name = DEFAULT_TABLE
        # 如果数据库中没有该表，返回空结果
        if not milvus_client.has_collection(table_name):
            return [], [], []
        
        feat = encode_image(img_path)
        vectors = milvus_client.search_vectors(table_name, [feat], top_k)
        vids = [str(x.id) for x in vectors[0]]
        #paths = mysql_cli.search_by_milvus_ids(vids, table_name)
        distances = [x.distance for x in vectors[0]]
        return distances, vids
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during search: {str(e)}")