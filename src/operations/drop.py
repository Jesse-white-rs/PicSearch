import sys
from config import DEFAULT_TABLE
from logs import LOGGER
from milvus_helpers import MilvusHelper
from mysql_helpers import MySQLHelper

# 删除指定表
def do_drop(table_name: str, milvus_cli: MilvusHelper, mysql_cli: MySQLHelper):
    try:
        if not milvus_cli.has_collection(table_name):
            LOGGER.debug(f"没有这个图库：{table_name}")
            return False, f"没有这个图库：{table_name}"
        pm_status = milvus_cli.delete_collection(table_name)
        if not milvus_cli.has_collection(f"{table_name}_ld"):
            tm_status = True
            if not pm_status:
                return False, "删除Milvus表失败"
        else:
            tm_status = milvus_cli.delete_collection(f"{table_name}_ld")
            if not pm_status or not tm_status:
                return False, "删除Milvus表失败"
        if not mysql_cli.delete_table(table_name):
            return False, "删除MySQL表失败"
        LOGGER.debug(f"成功删除图库: {table_name}")
        return True, "Success"
    except Exception as e:
        LOGGER.debug(f"删除表失败: {e}")
        return False, str(e)
