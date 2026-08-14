import sys
import pymysql
from config import MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PWD, MYSQL_DB
from logs import LOGGER
import traceback


class MySQLHelper():
    """
    MySQL数据库操作类
    主要功能包括创建表、插入数据、查询数据等
    连接信息通过配置文件获取

    """
    # 初始化 MySQLHelper 类并建立与 MySQL 数据库的连接
    def __init__(self):
        self.conn = pymysql.connect(host=MYSQL_HOST, user=MYSQL_USER, port=MYSQL_PORT, password=MYSQL_PWD,
                                    database=MYSQL_DB,
                                    local_infile=True,
                                    autocommit=True,
                                    connect_timeout=30, 
                                    read_timeout=30 )
        self.cursor = self.conn.cursor()

    def test_connection(self):
        # 测试数据库连接是否正常
        try:
            self.conn.ping()
        except Exception:
            self.conn = pymysql.connect(host=MYSQL_HOST, user=MYSQL_USER, port=MYSQL_PORT, password=MYSQL_PWD,
                                    database=MYSQL_DB,local_infile=True,
                                     autocommit=True,
                                    connect_timeout=30, 
                                    read_timeout=30)
            self.cursor = self.conn.cursor()

    def create_mysql_table(self, table_name):
        # 创建表
        self.test_connection()
        sql = "create table if not exists " + table_name + "(milvus_id BIGINT, image_path TEXT, customs_param TEXT, raw_url VARCHAR(255),commodity_id VARCHAR(255),UNIQUE KEY `raw_url` (raw_url,commodity_id),INDEX `idx_milvus_id` (`milvus_id`) );"
        try:
            self.cursor.execute(sql)
            return True
        except Exception as e:
            LOGGER.error(f"MYSQL ERROR: {traceback.format_exc()} with sql: {sql}")
            

    def load_data_to_mysql(self, table_name, data):
        # 将数据加载到MySQL表中，支持批量插入
        self.test_connection()
        sql = "insert into " + table_name + " (milvus_id,image_path,customs_param,raw_url,commodity_id) values (%s,%s,%s,%s,%s);"
        try:
            self.cursor.executemany(sql, data)
            self.conn.commit()
            return True
        except Exception as e:
            LOGGER.error(f"MYSQL ERROR: {e} with sql: {sql}")
            raise

    def search_by_milvus_ids(self, ids, table_name):
        # 根据 milvus_id 查询图片
        self.test_connection()
        str_ids = str(ids).replace('[', '').replace(']', '')
        sql = "select image_path from " + table_name + " where milvus_id in (" + str_ids + ") order by field (milvus_id," + str_ids + ");"
        try:
            self.cursor.execute(sql)
            results = self.cursor.fetchall()
            results = [res[0] for res in results]
            return results
        except Exception as e:
            LOGGER.error(f"MYSQL ERROR: {e} with sql: {sql}")
            

    def delete_table(self, table_name):
        # 删除MySQL表
        self.test_connection()
        sql = "drop table if exists " + table_name + ";"
        try:
            self.cursor.execute(sql)
            return True
        except Exception as e:
            LOGGER.error(f"MYSQL ERROR: {e} with sql: {sql}")
            

    def delete_all_data(self, table_name):
        # 清空MySQL表中的所有数据
        self.test_connection()
        sql = 'delete from ' + table_name + ';'
        try:
            self.cursor.execute(sql)
            self.conn.commit()
            return True
        except Exception as e:
            LOGGER.error(f"MYSQL ERROR: {e} with sql: {sql}")
            

    def count_table(self, table_name):
        # 统计MySQL表中的数据条数
        self.test_connection()
        sql = "select count(milvus_id) from " + table_name + ";"
        try:
            self.cursor.execute(sql)
            results = self.cursor.fetchall()
            return results[0][0]
        except Exception as e:
            LOGGER.error(f"MYSQL ERROR: {e} with sql: {sql}")
            

    def delete_by_milvus_id(self, table_name, milvus_id):
        # 根据 milvus_id 删除MySQL表中的数据
        self.test_connection()
        sql = f"delete from {table_name} where milvus_id = '{milvus_id}';"
        try:
            self.cursor.execute(sql)
            self.conn.commit()
            return True
        except Exception as e:
            LOGGER.error(f"MYSQL ERROR: {e} with sql: {sql}")
            return False

    def get_all_data(self, table_name, page_num=1, page_size=10):
        # 获取MySQL表中的所有数据，支持分页
        self.test_connection()
        try:
            # 首先获取总记录数
            count_sql = f"select count(*) from {table_name};"
            self.cursor.execute(count_sql)
            total = self.cursor.fetchone()[0]
            
            # 计算偏移量
            offset = (page_num - 1) * page_size
            
            # 获取分页数据
            sql = f"select milvus_id, image_path,customs_param,raw_url,commodity_id from {table_name} limit {offset}, {page_size};"
            self.cursor.execute(sql)
            results = self.cursor.fetchall()
            
            # 将结果转换为字典列表
            data = [{"milvus_id": str(row[0]), "image_path": row[1], "customs_param":row[2],"raw_url":row[3],"commodity_id":row[4] } for row in results]
            
            # 计算总页数
            total_pages = (total + page_size - 1) // page_size
            
            return {
                "total": total,
                "total_pages": total_pages,
                "current_page": page_num,
                "page_size": page_size,
                "data": data
            }
        except Exception as e:
            LOGGER.error(f"MYSQL ERROR: {e}")
            

    def get_image_path_by_id(self, table_name: str, milvus_id: str) -> str:
        # 通过 milvus_id 获取图片路径
        try:
            self.test_connection()
            sql = f"SELECT image_path FROM {table_name} WHERE milvus_id = %s"
            self.cursor.execute(sql, (milvus_id,))
            result = self.cursor.fetchone()
            return result[0] if result else None
        except Exception as e:
            LOGGER.error(f"MYSQL ERROR: {e}")
            raise e

    def get_customs_param_by_path(self, table_name: str, image_path: str = None) -> str:
        # 通过图片路径获取自定义参数
        try:
            self.test_connection()
            sql = f"SELECT customs_param FROM {table_name} WHERE image_path = %s"
            self.cursor.execute(sql, (image_path,))
            result = self.cursor.fetchone()
            return result[0] if result else None
        except Exception as e:
            LOGGER.error(f"MYSQL ERROR: {e}")
            raise e

    def get_milvus_id_by_pic_url(self, table_name: str, raw_url: str = None) -> str:
        # 通过图片的原始URL获取milvus_id
        try:
            self.test_connection()
            sql = f"SELECT milvus_id FROM {table_name} WHERE raw_url = %s"
            self.cursor.execute(sql, (raw_url,))
            result = self.cursor.fetchone()
            return result[0] if result else None
        except Exception as e:
            LOGGER.error(f"MYSQL ERROR: {e}")
            raise e
        
    def get_url_id_by_table_name(self, table_name: str,raw_url:str,commodity_id:str) -> str:
        # 通过图片的原始URL和商品ID获取milvus_id
        try:
            self.test_connection()
            sql = f"SELECT milvus_id FROM {table_name} WHERE raw_url = %s AND commodity_id = %s"
            self.cursor.execute(sql, (raw_url,commodity_id))
            result = self.cursor.fetchone()
            return result[0] if result else None
        except Exception as e:
            LOGGER.error(f"MYSQL ERROR: {e}")
            raise e

    def search_by_commodity_id(self, commodity_id: str,table_name: str):
        # 通过commodity_id查出所有同一系列的产品的milvus_id
        try: 
            self.test_connection()
            sql = f"SELECT milvus_id FROM {table_name} WHERE commodity_id = %s"
            self.cursor.execute(sql, (commodity_id,))
            results = self.cursor.fetchall()
            return [result[0] for result in results]
        except Exception as e:
            LOGGER.error(f"MYSQL ERROR: {e}")
    