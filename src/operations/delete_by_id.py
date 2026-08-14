import os
from logs import LOGGER

# 根据milvus_id删除指定数据
def do_delete_by_id(table_name, milvus_id, milvus_cli, mysql_cli,minio_cli):
    try:
        if not milvus_cli.has_collection(table_name):
            LOGGER.debug(f"没有这个图库：{table_name}")
            return False, f"没有这个图库：{table_name}"
        image_path= mysql_cli.get_image_path_by_id(table_name, milvus_id)
        status_minio = minio_cli.delete_image(image_path)
        status_mysql = mysql_cli.delete_by_milvus_id(table_name, milvus_id)
        status_milvus = milvus_cli.delete_entity_by_id(table_name, milvus_id)
        if milvus_cli.has_collection(f"{table_name}_ld"):
            status_milvus_ld = milvus_cli.delete_entity_by_id(f"{table_name}_ld", milvus_id)
        else:
            status_milvus_ld = True
        if status_mysql and status_milvus and status_minio and status_milvus_ld:
            LOGGER.debug(f"成功删除数据 id: {milvus_id} ")
            return True, "Success"
        else:
            return False, "删除数据失败"
    except Exception as e:
        LOGGER.debug(f"删除数据失败 : {e}")
        raise e 

def do_delete_by_id_syh(commodity_id,table_name,  milvus_cli, mysql_cli,minio_cli):
    try:
        if not milvus_cli.has_collection(table_name):
            LOGGER.debug(f"没有这个图库：{table_name}")
            return False, f"没有这个图库：{table_name}"
        milvus_ids = mysql_cli.search_by_commodity_id(commodity_id, table_name)
        
        # 根据milvus_ids 删除milvus数据 循环
        for milvus_id in milvus_ids:
            status_mysql = mysql_cli.delete_by_milvus_id(table_name, milvus_id)
            status_milvus = milvus_cli.delete_entity_by_id(table_name, milvus_id)
            if status_mysql and status_milvus :
                LOGGER.debug(f"成功删除数据 id: {milvus_id} ")
            else:
                return False, "删除数据失败"
        return True, "Success"
    except Exception as e:
        LOGGER.debug(f"删除数据失败 : {e}")
        raise e 