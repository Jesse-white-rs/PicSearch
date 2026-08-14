import pymysql
from config import MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PWD, MYSQL_DB
from logs import LOGGER
import traceback
from milvus_helpers import MilvusHelper
from mysql_helpers import MySQLHelper
import aiohttp
import uuid
from config import UPLOAD_PATH
from operations.upload import do_upload_byId
from encode import Resnet50
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor
import aiofiles

executor = ThreadPoolExecutor(max_workers=16)  # 增加线程数

MILVUS_CLI = MilvusHelper()
MYSQL_CLI  = MySQLHelper() 
MODEL = Resnet50()

# 创建全局aiohttp会话以复用连接
session = None

async def get_session():
    global session
    if session is None:
        timeout = aiohttp.ClientTimeout(total=60)
        session = aiohttp.ClientSession(timeout=timeout)
    return session

async def download_image(pic_url):
    """使用aiohttp异步下载图片，复用连接提高性能"""
    session = await get_session()
    try:
        async with session.get(pic_url) as response:
            if response.status == 200:
                return await response.read()
            else:
                LOGGER.error(f"下载图片失败，状态码: {response.status}, URL: {pic_url}")
                return None
    except Exception as e:
        LOGGER.error(f"下载图片异常: {e}, URL: {pic_url}")
        return None

class DatabaseManager:
    def __init__(self):
        # 初始化数据库连接和游标
        self.conn = None
        self.cursor = None
        self.test_connection()

    def test_connection(self):
        """连接数据库并保持连接"""
        try:
            # 检查连接是否有效，若无效则重新连接
            if self.conn is None or not self.conn.open:
                self.conn = pymysql.connect(
                    host=MYSQL_HOST,
                    user=MYSQL_USER,
                    port=MYSQL_PORT,
                    password=MYSQL_PWD,
                    database=MYSQL_DB,
                    local_infile=True,
                    autocommit=True,
                    connect_timeout=300000,
                    read_timeout=300000
                )
                self.cursor = self.conn.cursor()
                LOGGER.info("MySQL连接成功！")
        except Exception as e:
            # 连接失败时输出错误信息
            LOGGER.error(f"数据库连接失败: {str(e)}")
            traceback.print_exc()

    async def copy_bsb_image_record(self):
        """将 bsb_image_record 表的数据复制到 commodity 表"""
        try:
            query = "SELECT image_id, commodity_id, image_url FROM bsb_image_record"
            self.cursor.execute(query)
            results = self.cursor.fetchall()
            
            # 批量插入数据库
            batch_data = []
            for row in results:
                image_id, commodity_id, image_url = row
                milvus_id = image_id  # 将 image_id 复制到 milvus_id
                raw_url = f"https://www.sellersuniononline.com{image_url}"  # 修改 image_url 前缀
                batch_data.append((milvus_id, commodity_id, raw_url))
            
            # 批量插入数据库
            insert_query = """
            INSERT INTO commodity (milvus_id, commodity_id, raw_url) 
            VALUES (%s, %s, %s)
            """
            self.cursor.executemany(insert_query, batch_data)
            self.conn.commit()
            
            # 并行处理图片，使用semaphore控制并发数
            semaphore = asyncio.Semaphore(10)  # 限制并发数，避免内存溢出
            
            async def process_single(row):
                async with semaphore:
                    image_id, commodity_id, image_url = row
                    milvus_id = image_id
                    raw_url = f"https://www.sellersuniononline.com{image_url}"
                    
                    await self.image_process(raw_url, milvus_id, 'commodity')
                    LOGGER.info(f"成功处理图片: milvus_id={milvus_id}, commodity_id={commodity_id}")
            
            # 使用asyncio.gather并行处理所有图片
            tasks = [process_single(row) for row in results]
            await asyncio.gather(*tasks, return_exceptions=True)
            
        except Exception as e:
            LOGGER.error(f"复制数据失败: {str(e)}")
            traceback.print_exc()

    async def image_process(self, raw_url, milvus_id, table_name):
        """图片处理与向量上传"""
        temp_img_path = None
        try:
            # 异步下载图片
            img_content = await download_image(raw_url)
            if img_content is None:
                LOGGER.warning(f"图片下载失败: {raw_url}")
                return
                
            # 异步写入文件
            temp_img_path = os.path.join(UPLOAD_PATH, f"temp_{uuid.uuid4().hex}.jpg")
            async with aiofiles.open(temp_img_path, 'wb') as f:
                await f.write(img_content)

            # 在线程池中执行CPU密集型任务
            loop = asyncio.get_event_loop()
            success_id = await loop.run_in_executor(
                executor, 
                do_upload_byId, 
                table_name, milvus_id, MODEL, MILVUS_CLI, temp_img_path
            )
            
            LOGGER.info(f"图片向量数据上传成功: {success_id}")

        except Exception as e:
            LOGGER.error(f"图片处理失败: {str(e)}")
            traceback.print_exc()
        finally:
            # 清理临时文件
            if temp_img_path and os.path.exists(temp_img_path):
                try:
                    os.remove(temp_img_path)
                except:
                    pass
                    
    async def close_session(self):
        """关闭aiohttp会话"""
        global session
        if session:
            await session.close()
            session = None

    def close(self):
        """关闭连接"""
        if self.cursor:
            self.cursor.close()
        if self.conn:
            self.conn.close()

# 使用示例
if __name__ == "__main__":
    import time
    
    async def main():
        start_time = time.time()
        db_manager = DatabaseManager()

        # 创建milvus数据库，关闭自动生成主键
        MILVUS_CLI.create_collection_no_autoid('commodity')
        MILVUS_CLI.create_index('commodity')

        # 创建mysql数据库 commodity 表
        MYSQL_CLI.create_mysql_table('commodity')

        # 将 bsb_image_record 表的数据复制到 commodity 表并处理图片
        await db_manager.copy_bsb_image_record()

        # 关闭连接和会话
        await db_manager.close_session()
        db_manager.close()
        
        end_time = time.time()
        LOGGER.info(f"任务完成，总耗时: {end_time - start_time:.2f}秒")
    
    # 运行主程序
    asyncio.run(main())
