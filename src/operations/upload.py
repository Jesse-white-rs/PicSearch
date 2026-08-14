import sys
from config import DEFAULT_TABLE
from logs import LOGGER
from milvus_helpers import MilvusHelper
from mysql_helpers import MySQLHelper
from encode import Resnet50
from text_encode import encode_image

# 上传图片数据到 Milvus 和 MySQL
# def do_upload(commodity_id, table_name: str, object_name: str, customs_param: str, raw_url: str, 
#               model: Resnet50, milvus_client: MilvusHelper, mysql_cli: MySQLHelper, 
#               temp_img_path: str = None, enable_low_dimension: bool = False,just_low_dimension: bool = False):      
#     """
#     上传图片数据到 Milvus 和 MySQL

#     Args:
#         table_name: 表名
#         object_name: MinIO 对象名称（原来的 img_path）
#         customs_param: 自定义参数
#         raw_url: 原始图片URL
#         model: ResNet50 模型
#         milvus_client: Milvus 客户端
#         mysql_cli: MySQL 客户端
#         temp_img_path: 临时图片路径（用于特征提取）
#         enable_low_dimension: 是否启用低维度集合
#     """
#     try:
#         if not just_low_dimension:
#             # 使用临时文件路径进行特征提取
#             img_path_for_feature = temp_img_path if temp_img_path else object_name
#             # 提取图像特征
#             LOGGER.debug(f"-------ResNet50解析图片获取向量-------")
#             feat = model.resnet50_extract_feat(img_path_for_feature)
#             LOGGER.debug(f"-------提取结束，开始插入Milvus-------")
#             ids = milvus_client.insert(table_name, [feat])
#             if ids is None:
#                 return ids
#             LOGGER.debug(f"向量高维度表：{table_name} 插入数据成功，Milvus ID: {ids[0]}")
#         if enable_low_dimension:
#             low_dim_table_name = f"{table_name}_ld"
#             # 检查低维度集合是否存在
#             if not milvus_client.has_collection(low_dim_table_name):
#                 milvus_client.create_collection_for_text_search(low_dim_table_name)
#                 milvus_client.create_index_for_text_search(low_dim_table_name)
#             LOGGER.debug(f"-------CLIP解析文字获取向量-------")
#             feat_text = encode_image(img_path_for_feature)
#             LOGGER.debug(f"-------提取结束，开始插入低维度Milvus-------")
#             # 依照高维度milvus_id插入低维度集合,通过指定id的方式
#             if milvus_client.insert_by_id(low_dim_table_name,[feat_text],ids):
#                 LOGGER.debug(f"向量低维度表：{low_dim_table_name} 插入数据成功，Milvus ID: {ids[0]}")
#         # 在数据库中存储 MinIO 对象名，而不是本地路径
#         data = [(str(ids[0]), object_name, customs_param, raw_url,commodity_id)]
#         if just_low_dimension:
#             table_name = table_name + '_ld'
#         if mysql_cli.load_data_to_mysql(table_name, data):
#             LOGGER.debug(f"上传图片数据到 MySQL 表 {table_name} 成功，Milvus ID: {ids[0]}")
#         return ids[0]
#     except Exception as e:
#         LOGGER.error(f"Error with upload : {e}")
def do_upload(
        commodity_id,
        table_name: str,
        object_name: str,
        customs_param: str,
        raw_url: str,
        model,
        milvus_client,
        mysql_cli,
        temp_img_path: str = None,
        enable_low_dimension: bool = False,
        just_low_dimension: bool = False
    ):
    import torch
    import gc

    feat = None
    feat_text = None
    ids = None

    try:
        # 统一路径
        img_path_for_feature = temp_img_path if temp_img_path else object_name

        # =========================
        # 高维向量
        # =========================
        if not just_low_dimension:
            LOGGER.debug("-------ResNet50解析图片获取向量-------")

            # 🔥 关键：关闭梯度
            with torch.no_grad():
                feat = model.resnet50_extract_feat(img_path_for_feature)

            LOGGER.debug("-------提取结束，开始插入Milvus-------")

            ids = milvus_client.insert(table_name, [feat])

            if ids is None:
                return None

            LOGGER.debug(f"向量高维度表：{table_name} 插入成功，Milvus ID: {ids[0]}")

            # 🔥 关键：立即 flush（防内存堆积）
            try:
                milvus_client.flush([table_name])
            except Exception as e:
                LOGGER.warning(f"Milvus flush 失败: {e}")

        # =========================
        # 低维向量（CLIP）
        # =========================
        if enable_low_dimension:
            low_dim_table_name = f"{table_name}_ld"

            if not milvus_client.has_collection(low_dim_table_name):
                milvus_client.create_collection_for_text_search(low_dim_table_name)
                milvus_client.create_index_for_text_search(low_dim_table_name)

            LOGGER.debug("-------CLIP解析图片获取向量-------")

            # 🔥 关键：关闭梯度
            with torch.no_grad():
                feat_text = encode_image(img_path_for_feature)

            LOGGER.debug("-------提取结束，开始插入低维度Milvus-------")

            if milvus_client.insert_by_id(low_dim_table_name, [feat_text], ids):
                LOGGER.debug(f"低维表：{low_dim_table_name} 插入成功，Milvus ID: {ids[0]}")

            # 🔥 flush
            try:
                milvus_client.flush([low_dim_table_name])
            except Exception as e:
                LOGGER.warning(f"Milvus flush 失败: {e}")

        # =========================
        # MySQL 入库
        # =========================
        data = [(str(ids[0]), object_name, customs_param, raw_url, commodity_id)]

        mysql_table = table_name + '_ld' if just_low_dimension else table_name

        if mysql_cli.load_data_to_mysql(mysql_table, data):
            LOGGER.debug(f"MySQL 表 {mysql_table} 插入成功，Milvus ID: {ids[0]}")

        return ids[0]

    except Exception as e:
        LOGGER.error(f"Error with upload : {e}")
        return None

    finally:
        # =========================
        # 🔥 关键：强制释放内存
        # =========================
        try:
            if feat is not None:
                del feat
            if feat_text is not None:
                del feat_text
            if ids is not None:
                del ids
        except Exception:
            pass

        # 强制 GC
        gc.collect()

        # 如果使用 GPU（非常重要）
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass          

def create_table(table_name: str, milvus_client: MilvusHelper, mysql_cli: MySQLHelper, enable_low_dimension: bool = False,just_low_dimension: bool = False):
    try:
        LOGGER.debug(f"-----执行图库表初始化，若表不存在则创建，图库名：{table_name}，是否启用低维度集合：{enable_low_dimension}-----")
        milvus_client.test_connection()
        # 判断是否创建低维度集合
        if enable_low_dimension:
            low_dim_table_name = f"{table_name}_ld"  # 添加后缀 _ld 用于低维度集合
            # 检查低维度集合是否存在
            if not milvus_client.has_collection(low_dim_table_name):
                # 创建低维度集合
                if milvus_client.create_collection_for_text_search(low_dim_table_name) and milvus_client.create_index_for_text_search(low_dim_table_name):
                    LOGGER.debug(f"向量低维度表：{low_dim_table_name} 创建成功。")
                else:
                    LOGGER.error(f"{low_dim_table_name} 创建失败。")
            else:
                LOGGER.debug(f"向量低维度表{low_dim_table_name} 已存在，无需创建。")
                
            # 判断高维度集合是否存在
            if not milvus_client.has_collection(table_name):
                # 创建高维度集合
                if milvus_client.create_collection(table_name) and milvus_client.create_index(table_name):
                    LOGGER.debug(f"向量高维度表：{table_name} 创建成功。")
                else:
                    LOGGER.error(f"{table_name} 创建失败。")
            else:
                LOGGER.debug(f"向量高维度表{table_name} 已存在，无需创建。")
        elif just_low_dimension:
            LOGGER.debug(f"只创建向量低维度表{table_name} 。")
            low_dim_table_name = f"{table_name}_ld"  # 添加后缀 _ld 用于低维度集合
            # 检查低维度集合是否存在
            if not milvus_client.has_collection(low_dim_table_name):
                # 创建低维度集合
                if milvus_client.create_collection_for_text_search(low_dim_table_name) and milvus_client.create_index_for_text_search(low_dim_table_name):
                    LOGGER.debug(f"向量低维度表：{low_dim_table_name} 创建成功。")
                else:
                    LOGGER.error(f"{low_dim_table_name} 创建失败。")
            else:
                LOGGER.debug(f"向量低维度表{low_dim_table_name} 已存在，无需创建。")
        else:
            # 检查高维度集合是否存在
            if not milvus_client.has_collection(table_name):
                # 创建高维度集合
                if milvus_client.create_collection(table_name) and milvus_client.create_index(table_name):
                    LOGGER.debug(f"向量高维度表{table_name} 创建成功。")
                else:
                    LOGGER.error(f"向量高维度表{table_name} 创建失败。")
            else:
                LOGGER.debug(f"{table_name} 已存在，无需创建。")
        # 创建 MySQL 表
        mysql_cli.create_mysql_table(table_name)

    except Exception as e:
        LOGGER.error(f"Error with creating table: {e}")



def do_upload_syh(commodity_id, milvus_id,table_name: str, object_name: str, customs_param: str, raw_url: str, 
              model: Resnet50, milvus_client: MilvusHelper, mysql_cli: MySQLHelper, 
              temp_img_path: str = None):      
    try:
        milvus_client.test_connection()
        # 使用临时文件路径进行特征提取
        img_path_for_feature = temp_img_path if temp_img_path else object_name
        # 检查milvus集合是否存在
        if not milvus_client.has_collection(table_name):
            milvus_client.create_collection_for_text_search(table_name)
            milvus_client.create_index_for_text_search(table_name)
        else:
            LOGGER.debug(f"-------CLIP解析图片获取向量-------")
            feat_text = encode_image(img_path_for_feature)
            LOGGER.debug(f"-------提取结束，开始插入Milvus-------")
            if milvus_client.insert_by_id(table_name,[feat_text],[milvus_id]):
                LOGGER.debug(f"向量表：{table_name} 插入数据成功，Milvus ID: {milvus_id}")
            # 在数据库中存储 MinIO 对象名，而不是本地路径
            data = [(str(milvus_id), object_name, customs_param, raw_url,commodity_id)]
            if mysql_cli.load_data_to_mysql(table_name, data):
                LOGGER.debug(f"上传图片数据到 MySQL 表 {table_name} 成功，Milvus ID: {milvus_id}")
            return milvus_id,customs_param
    except Exception as e:
        LOGGER.error(f"上传出错 : {e}")
               

def create_table_syh(table_name: str, milvus_client: MilvusHelper, mysql_cli: MySQLHelper):
    try:
        milvus_client.test_connection()
        # 检查milvus集合是否存在
        if not milvus_client.has_collection(table_name):
                # 创建低维度集合
            if milvus_client.create_collection_for_text_search(table_name) and milvus_client.create_index_for_text_search(table_name):
                LOGGER.debug(f"向量表：{table_name} 创建成功。")
            else:
                LOGGER.error(f"{table_name} 创建失败。")
        else:
            LOGGER.debug(f"向量表{table_name} 已存在，无需创建。")
        
        # 创建 MySQL 表
        mysql_cli.create_mysql_table(table_name)
    except Exception as e:
        LOGGER.error(f"Error with creating table: {e}")

