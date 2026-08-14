import uvicorn
import os
from diskcache import Cache
from fastapi import FastAPI, File, UploadFile, Query,Request
from fastapi.param_functions import Form
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse
from encode import Resnet50
from milvus_helpers import MilvusHelper
from mysql_helpers import MySQLHelper
from config import TOP_K, UPLOAD_PATH
from operations.load import do_load_to_minio
from operations.upload import  create_table,do_upload,do_upload_syh,create_table_syh
from operations.search import do_search,do_search_by_text,do_search_syh
from operations.count import do_count
from operations.drop import do_drop
from operations.delete_by_id import do_delete_by_id,do_delete_by_id_syh
from operations.get_all import do_get_all
from logs import LOGGER
from pydantic import BaseModel
from typing import List, Optional
import uuid
import requests
import aiofiles
from fastapi import BackgroundTasks
from minio_helpers import MinioHelper
import asyncio
from typing import List, Optional
from concurrent.futures import ThreadPoolExecutor
import time
import gc

executor = ThreadPoolExecutor(max_workers=8) 
# 异步上传图片到 MinIO
async def upload_image_to_minio(img_content, table_name, suffix):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(executor, MINIO_CLI.upload_image, img_content, table_name, suffix)
# 异步下载图片
async def download_image(pic_url):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(executor, requests.get, pic_url)

app = FastAPI()
origins = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# 初始化模型和数据库连接
MODEL = Resnet50()
MILVUS_CLI = MilvusHelper()
MYSQL_CLI = MySQLHelper()
MINIO_CLI = MinioHelper()

# 创建临时文件夹
if not os.path.exists(UPLOAD_PATH):
    os.makedirs(UPLOAD_PATH)
    LOGGER.info(f"已创建临时文件夹:{UPLOAD_PATH}")
# 定义请求和响应模型
class Item(BaseModel):
    table_name: str
    pic_location: str
# 统一响应模型
class ResponseModel(BaseModel):
    status: bool
    message: str
    data: Optional[dict] = None

# 获取图片内容接口
@app.get('/pic-search/get-img')
def get_img_content(img_id: str, pic_table: str):

    try:
        # 从 MySQL 中获取图片路径
        object_name = MYSQL_CLI.get_image_path_by_id(pic_table, img_id)
        if not object_name:
            return ResponseModel(status=False, message="图片不存在或已被删除")
        # 从 MinIO 下载图片内容并直接返回
        image_content = MINIO_CLI.download_image(object_name)
        from starlette.responses import Response
        return Response(content=image_content, media_type="image/jpeg")
    except Exception as e:
        LOGGER.error(f"Get image content error: {e}")
        return ResponseModel(status=False, message=str(e))

# 获取加载目录进度接口
@app.get('/pic-search/load-directory-progress')
def get_progress(cache_path: str = './tmp'):

    try:
        cache = Cache(cache_path)
        progress = {
            "current": cache.get('current', 0),
            "total": cache.get('total', 0)
        }
        return ResponseModel(status=True, message="成功获取加载进度", data=progress)
    except Exception as e:
        LOGGER.error(f"Get progress error: {e}")
        return ResponseModel(status=False, message=str(e))

# 加载目录图片到 MinIO 接口
@app.post('/pic-search/load-directory-minio')
async def load_images_to_minio(item: Item, background_tasks: BackgroundTasks):

    try:
        # 确保 item.table_name 和 item.pic_location 都不为空
        if not item.table_name:
            return ResponseModel(status=False, message='请传入表名')
        if not item.pic_location:
            return ResponseModel(status=False, message='请传入服务器文件夹名称')
        # 拼接路径
        pic_path = os.path.join('/data', item.pic_location)
        print(f"开始加载图片到 MinIO: {pic_path}") 
        # 检查路径是否存在
        if not os.path.exists(pic_path):
            return ResponseModel(status=False, message=f"The directory {pic_path} does not exist.")
        # 异步执行长时间操作
        background_tasks.add_task(do_load_to_minio, item.table_name, pic_path, MODEL, MILVUS_CLI, MYSQL_CLI, MINIO_CLI)
        return ResponseModel(status=True, message="图片加载到 MinIO 任务已开始处理")
    except Exception as e:
        LOGGER.error(e)
        return ResponseModel(status=False, message=str(e))

# 上传图片接口
@app.post('/pic-search/pic-upload')
async def upload_images(
        image: UploadFile = File(None),
        pic_url: Optional[str] = Form(None),
        table_name: str = Form(...),
        customs_param: Optional[str] = Form(None),
        commodity_id: str = Form(...),
        enable_low_dimension: Optional[bool] = Form(False),
        just_low_dimension: Optional[bool] = Form(False)
):

    LOGGER.debug(f"*****************将上传的信息：图库名：{table_name}，自定义参数：{customs_param}，图片链接：{pic_url}******************")
    try:
        # 创建数据库表 （如果不存在）
        create_table(table_name, MILVUS_CLI, MYSQL_CLI, enable_low_dimension, just_low_dimension)
        # 优数要求设立flag来判断图片是否已上传
        flag = MYSQL_CLI.get_url_id_by_table_name(table_name, pic_url, commodity_id)
        if flag:
            return ResponseModel(status=True, message="已存在此图", data={"imgId": str(flag)})
        # 如果没有上传图片也没有提供图片链接，返回错误
        if image is None and pic_url is None:
            return ResponseModel(status=False, message='您未上传图片，也没有提供图片链接')
        # 初始化变量
        object_name = None
        img_content = None
        # 选择图片来源：上传文件或图片链接
        if image is not None:
            LOGGER.debug(f"-----获取到上传的图片文件-----")
            # 读取图片内容
            img_content = await image.read()
            suffix = os.path.splitext(image.filename)[1] or ".jpg"
            # 异步上传到 MinIO
            object_name, presigned_url = await upload_image_to_minio(img_content, table_name, suffix)
            LOGGER.debug(f"成功上传图片到minio：{object_name}")
        elif pic_url:
            LOGGER.debug(f"-----获取到图片链接-----")
            # 检查是否已存在（基于 pic_url）
            existing_milvus_id = MYSQL_CLI.get_milvus_id_by_pic_url(table_name, pic_url)
            if existing_milvus_id:
                return ResponseModel(status=True, message="已存在此图", data={"imgId": str(existing_milvus_id)})
            # 异步下载图片
            img_data = await download_image(pic_url)
            if img_data.status_code == 200:
                img_content = img_data.content
                suffix = os.path.splitext(pic_url)[1] or ".jpg"
                # 异步上传到 MinIO
                object_name, presigned_url = await upload_image_to_minio(img_content, table_name, suffix)
                LOGGER.debug(f"成功上传图片到minio: {object_name}")
            else:
                return ResponseModel(status=False, message=f"图片链接无法访问: {pic_url}")
        if object_name is None:
            return ResponseModel(status=False, message="图片上传失败")
        # 将图片内容保存到临时文件用于特征提取
        temp_img_path = os.path.join(UPLOAD_PATH, f"temp_{uuid.uuid4().hex}.jpg")
        with open(temp_img_path, "wb") as f:
            f.write(img_content)
        try:
            img_id = do_upload(commodity_id, table_name, object_name, customs_param, pic_url, MODEL, MILVUS_CLI, MYSQL_CLI, temp_img_path, enable_low_dimension,just_low_dimension)
            if img_id is None:
                return ResponseModel(status=False, message="上传图片失败")
            LOGGER.debug(f"**************成功上传！****************")
            return ResponseModel(status=True, message="成功上传图片", data={"imgId": str(img_id)})
        finally:
            # 清理临时文件
            if os.path.exists(temp_img_path):
                os.remove(temp_img_path)
            del img_content
            del object_name
            gc.collect()
    except Exception as e:
        LOGGER.error(e)
        return ResponseModel(status=False, message=str(e))

# 图片搜索辅助函数
def fun_run(distance,vid):

    # customs_param = MySQLHelper().get_customs_param_by_path(table_name, path)
    # 将距离转换为相似度百分比  欧几里得距离 转 相似度
    similarity_value = max(0, min(100, 1 / (1 + distance) * 100))
    # 如果similarity_value在50%以下，则将similarity_value设置为0%
    if similarity_value < 40:
       similarity_value = 0
    return{
            "imgId": vid,
            "similarity": similarity_value,  
            "customsParams": ''
        }
# 图片搜索接口 by 上传图片
@app.post('/pic-search/pic-find')
async def search_images(
        image: UploadFile = File(...),
        topk: int = Form(TOP_K),
        table_name: str = Form(...)
):
    img_path = None
    try:
        if MILVUS_CLI.has_collection(table_name) is False:
            return ResponseModel(status=False, message=f"表 {table_name} 不存在")
        else:
            LOGGER.debug(f"***********搜索的目标图库{table_name}***************")
            # 1. 保存上传的图片
            content = await image.read()
            unique_filename = f"{uuid.uuid4()}{os.path.splitext(image.filename)[1]}"
            img_path = os.path.join(UPLOAD_PATH, unique_filename)
            # 使用异步方式保存文件
            async with aiofiles.open(img_path, "wb") as f:
                await f.write(content)
            # 2. 搜索
            distances, vids = do_search(table_name, img_path, topk, MODEL, MILVUS_CLI, MYSQL_CLI)
            results = []
            with ThreadPoolExecutor(max_workers=16) as executor:
                # 提交所有任务
                futures = [executor.submit(fun_run,  distance, vid) 
                        for distance,vid in zip(distances,vids)]     
                # 等待所有任务完成并收集结果
                for future in futures:
                    result = future.result()  # 获取返回的结果
                    results.append(result)
            # 3. 按相似度升序排序
            results.sort(key=lambda x: x["similarity"], reverse=True)
            for result in results:
                # 如果相似度为0，则设置为0%
                if result["similarity"] == 0:
                    result["similarity"] = "0%"
                else:
                    # 保留两位小数并转换为百分比格式
                    result["similarity"] = f"{result['similarity']:.2f}%" 
            LOGGER.debug(f"成功在{table_name}中查询获取相似度图片!")
            LOGGER.debug(f"搜索结果: {results}")
            LOGGER.debug(f"***********搜索结束***************")
            return ResponseModel(status=True, message="成功搜索图片", data={"results": results})
    except Exception as e:
        LOGGER.error(e)
        return ResponseModel(status=False, message=str(e))
    finally:
        if img_path and os.path.exists(img_path):
            try:
                os.remove(img_path)  # 删除上传的图片文件
            except Exception as e:
                LOGGER.error(f"删除文件失败: {e}")

# 文本搜索接口
@app.post('/pic-search/text-find')
async def search_text_images(
        query_text: str = Form(...),  # 接收文本查询
        topk: int = Form(TOP_K),     # 获取最相似的topk图像
        table_name: str = Form(...)  # 查询的Milvus表名
):
    if not MILVUS_CLI.has_collection(f"{table_name}_ld"):
        return ResponseModel(status=False, message=f"表 {table_name} 不存在")
    else:
        LOGGER.debug(f"***********搜索的目标图库{table_name}(_ld)***************")
    try:
        # 1. 调用 do_search_by_text 执行文本搜索
        distances, vids = do_search_by_text(
            table_name=f"{table_name}_ld", 
            query_text=query_text, 
            top_k=topk,
            milvus_client=MILVUS_CLI,
            mysql_cli=MYSQL_CLI
        )   
        # 如果没有找到相似结果
        if not distances:
            return ResponseModel(status=False, message="没有找到相关的图像")   
        # 2. 使用ThreadPoolExecutor并发计算相似度
        results_list = []
        with ThreadPoolExecutor(max_workers=16) as executor:
            futures = [executor.submit(fun_run, distance, vid) for distance, vid in zip(distances, vids)]
            for future in futures:
                result = future.result()
                results_list.append(result) 
        # 3. 按相似度排序
        results_list.sort(key=lambda x: x["similarity"], reverse=True)  
        # 4. 格式化相似度为百分比并返回
        for result in results_list:
            if result["similarity"] == 0:
                result["similarity"] = "0%"  # 将0%标记
            else:
                result["similarity"] = f"{result['similarity']:.2f}%"  # 保留两位小数   
        return ResponseModel(status=True, message="成功搜索图片", data={"results": results_list})
    except Exception as e:
        LOGGER.error(f"文本搜索时发生错误: {str(e)}")
        return ResponseModel(status=False, message=f"发生错误: {str(e)}")
    finally:
        LOGGER.debug(f"***********搜索结束***************")
        
# 图片数量统计接口
@app.post('/pic-search/pic-count')
async def count_images(table_name: str = None):
    try:
        num = do_count(table_name, MILVUS_CLI)
        return ResponseModel(status=True, message="成功获取图片数量", data={"num": num})
    except Exception as e:
        LOGGER.error(e)
        return ResponseModel(status=False, message=str(e))

# 删除图库表接口
@app.post('/pic-search/pic-table-data-destroy')
async def drop_tables(table_name: str = Query(..., description="部门向量数据库表名")):
    LOGGER.debug(f"***********将销毁图库：{table_name}***************")
    try:
        if not table_name:
            return ResponseModel(status=False, message='未传入图库表名')
        status, mes = do_drop(table_name, MILVUS_CLI, MYSQL_CLI)
        return ResponseModel(status=status, message=mes)
    except Exception as e:
        LOGGER.error(e)
        return ResponseModel(status=False, message=str(e))
    finally:
        LOGGER.debug(f"***********销毁图库结束***************")

# 删除图片接口
@app.delete('/pic-search/pic-delete')
async def delete_by_id(table_name: str, milvus_id: str):
    LOGGER.debug(f"***********将删除图片：{milvus_id}，所在图库：{table_name}***************")
    try:
        if not table_name:
            return ResponseModel(status=False, message='未传入图库表名')
        del_status, mes = do_delete_by_id(table_name, milvus_id, MILVUS_CLI, MYSQL_CLI,MINIO_CLI)
        return ResponseModel(status=del_status, message=mes)
    except Exception as e:
        LOGGER.error(f"Error: {e}")
        return ResponseModel(status=False, message=str(e))
    finally:
        LOGGER.debug(f"***********删除图片结束***************")

# 获取图库分页数据接口
@app.get('/pic-search/pic-data-page')
async def get_all_data(
        table_name: str,
        page: int = Query(1, ge=1, description="页码，从1开始"),
        size: int = Query(10, ge=1, le=100, description="每页数量，1-100之间")
):
    try:
        data = do_get_all(table_name, MYSQL_CLI, page, size)
        LOGGER.info(f"成功获取公司图库分页数据:{table_name}, page:{page}, size:{size}")
        return ResponseModel(status=True, message="成功获取分页数据", data=data)
    except Exception as e:
        LOGGER.error(e)
        return ResponseModel(status=False, message=str(e))

# 盛禹衡-图片上传接口
@app.post('/pic-search/pic-upload-syh')
async def upload_images(
        commodity_id: str = Form(...),        # 必填（放最前）手动指定 商品id
        milvus_id: str = Form(...),            # 必填（放前）手动指定milvus id
        image: UploadFile = File(...),         # 必填 图片文件
        pic_url: Optional[str] = Form(None),   # 可选  图片名
        table_name: str = Form('syh'),         # 默认图库syh
        customs_param: Optional[str] = Form(None),# 图片uuid
):

    LOGGER.debug(f"*****************syh将上传的信息：图库名：{table_name}，文件名：{commodity_id}，图片链接：{pic_url}******************")
    try:
        # 将milvus id转成int类型的
        milvus_id = int(milvus_id)
        # 创建数据库表 （如果不存在）
        create_table_syh(table_name, MILVUS_CLI, MYSQL_CLI)
        # 设立flag来判断图片是否已上传 ，这里判断逻辑为图片名+图片uuid
        if pic_url is None:
            # 获取上传文件的名字
            pic_url = f"{image.filename}{commodity_id}"
        flag = MYSQL_CLI.get_url_id_by_table_name(table_name, pic_url, commodity_id)
        if flag:
            return ResponseModel(status=True, message="已存在此图", data={"imgId": str(flag)})
        # 如果没有上传图片也没有提供图片链接，返回错误
        if image is None:
            return ResponseModel(status=False, message='您未上传图片')
        # 初始化变量
        object_name = None
        img_content = None
        # 选择图片来源：上传文件或图片链接
        if image is not None:
            LOGGER.debug(f"-----获取到上传的图片文件-----")
            # 读取图片内容
            img_content = await image.read()
            suffix = os.path.splitext(image.filename)[1] or ".jpg"
            # 异步上传到 MinIO
            object_name, presigned_url = await upload_image_to_minio(img_content, table_name, suffix)
            LOGGER.debug(f"成功上传图片到minio：{object_name}")
        if object_name is None:
            return ResponseModel(status=False, message="图片上传失败")
        # 将图片内容保存到临时文件用于特征提取
        temp_img_path = os.path.join(UPLOAD_PATH, f"temp_{uuid.uuid4().hex}.jpg")
        with open(temp_img_path, "wb") as f:
            f.write(img_content)
        try:
            img_id,img_uuid = do_upload_syh(commodity_id, milvus_id,table_name, object_name, customs_param, pic_url, MODEL, MILVUS_CLI, MYSQL_CLI, temp_img_path)
            if img_id is None:
                return ResponseModel(status=False, message="上传图片失败")
            LOGGER.debug(f"**************成功上传！****************")
            return ResponseModel(status=True, message="成功上传图片", data={"imgId": str(img_id),"imgUuid": str(img_uuid)})
        finally:
            # 清理临时文件
            if os.path.exists(temp_img_path):
                os.remove(temp_img_path)
    except Exception as e:
        LOGGER.error(e)
        return ResponseModel(status=False, message=str(e))

# 盛禹衡-图片删除接口
@app.delete('/pic-search/pic-delete-syh')
async def delete_by_id_syh(commodity_id: str,table_name: str = Form('syh')):
    LOGGER.debug(f"***********将删除图片：{commodity_id}，所在图库：{table_name}***************")
    try:
        if not table_name:
            return ResponseModel(status=False, message='未传入图库表名')
        del_status, mes = do_delete_by_id_syh(commodity_id,table_name, MILVUS_CLI, MYSQL_CLI,MINIO_CLI)
        return ResponseModel(status=del_status, message=mes)
    except Exception as e:
        LOGGER.error(f"Error: {e}")
        return ResponseModel(status=False, message=str(e))
    finally:
        LOGGER.debug(f"***********删除图片结束***************")

# 盛禹衡-图片删除接口
@app.delete('/pic-search/pic-delete-one-syh')
async def delete_by_milvus_id_syh(milvus_id: str,table_name: str = Form('syh')):
    LOGGER.debug(f"***********将删除图片：{milvus_id}，所在图库：{table_name}***************")
    try:
        if not table_name:
            return ResponseModel(status=False, message='未传入图库表名')
        del_status, mes = do_delete_by_id(table_name, milvus_id, MILVUS_CLI, MYSQL_CLI,MINIO_CLI)
        return ResponseModel(status=del_status, message=mes)
    except Exception as e:
        LOGGER.error(f"Error: {e}")
        return ResponseModel(status=False, message=str(e))
    finally:
        LOGGER.debug(f"***********删除图片结束***************")

# 盛禹衡-图片搜索接口
@app.post('/pic-search/pic-find-syh')
async def search_images(
        image: UploadFile = File(...),
        topk: int = Form(TOP_K),
        table_name: str = Form('syh')
):
    img_path = None
    try:
        if MILVUS_CLI.has_collection(table_name) is False:
            return ResponseModel(status=False, message=f"表 {table_name} 不存在")
        else:
            LOGGER.debug(f"***********搜索的目标图库{table_name}***************")
            # 1. 保存上传的图片
            content = await image.read()
            unique_filename = f"{uuid.uuid4()}{os.path.splitext(image.filename)[1]}"
            img_path = os.path.join(UPLOAD_PATH, unique_filename)
            # 使用异步方式保存文件
            async with aiofiles.open(img_path, "wb") as f:
                await f.write(content)
            # 2. 搜索
            distances, vids = do_search_syh(table_name, img_path, topk, MODEL, MILVUS_CLI, MYSQL_CLI)
            results = []
            with ThreadPoolExecutor(max_workers=16) as executor:
                # 提交所有任务
                futures = [executor.submit(fun_run,  distance, vid) 
                        for distance,vid in zip(distances,vids)]     
                # 等待所有任务完成并收集结果
                for future in futures:
                    result = future.result()  # 获取返回的结果
                    results.append(result)
            # 3. 按相似度升序排序
            results.sort(key=lambda x: x["similarity"], reverse=True)
            for result in results:
                # 如果相似度为0，则设置为0%
                if result["similarity"] == 0:
                    result["similarity"] = "0%"
                else:
                    # 保留两位小数并转换为百分比格式
                    result["similarity"] = f"{result['similarity']:.2f}%" 
            LOGGER.debug(f"成功在{table_name}中查询获取相似度图片!")
            LOGGER.debug(f"搜索结果: {results}")
            LOGGER.debug(f"***********搜索结束***************")
            return ResponseModel(status=True, message="成功搜索图片", data={"results": results})
    except Exception as e:
        LOGGER.error(e)
        return ResponseModel(status=False, message=str(e))
    finally:
        if img_path and os.path.exists(img_path):
            try:
                os.remove(img_path)  # 删除上传的图片文件
            except Exception as e:
                LOGGER.error(f"删除文件失败: {e}")

# 盛禹衡-文本搜索接口
@app.post('/pic-search/text-find-syh')
async def search_text_images(
        query_text: str = Form(...),  # 接收文本查询
        topk: int = Form(TOP_K),     # 获取最相似的topk图像
        table_name: str = Form('syh')  # 查询的Milvus表名
):
    if not MILVUS_CLI.has_collection(f"{table_name}"):
        return ResponseModel(status=False, message=f"表 {table_name} 不存在")
    else:
        LOGGER.debug(f"***********搜索的目标图库{table_name}***************")
    try:
        # 1. 调用 do_search_by_text 执行文本搜索
        distances, vids = do_search_by_text(
            table_name=f"{table_name}", 
            query_text=query_text, 
            top_k=topk,
            milvus_client=MILVUS_CLI,
            mysql_cli=MYSQL_CLI
        )   
        # 如果没有找到相似结果
        if not distances:
            return ResponseModel(status=False, message="没有找到相关的图像")   
        # 2. 使用ThreadPoolExecutor并发计算相似度
        results_list = []
        with ThreadPoolExecutor(max_workers=16) as executor:
            futures = [executor.submit(fun_run, distance, vid) for distance, vid in zip(distances, vids)]
            for future in futures:
                result = future.result()
                results_list.append(result) 
        # 3. 按相似度排序
        results_list.sort(key=lambda x: x["similarity"], reverse=True)  
        # 4. 格式化相似度为百分比并返回
        for result in results_list:
            if result["similarity"] == 0:
                result["similarity"] = "0%"  # 将0%标记
            else:
                result["similarity"] = f"{result['similarity']:.2f}%"  # 保留两位小数   
        return ResponseModel(status=True, message="成功搜索图片", data={"results": results_list})
    except Exception as e:
        LOGGER.error(f"文本搜索时发生错误: {str(e)}")
        return ResponseModel(status=False, message=f"发生错误: {str(e)}")
    finally:
        LOGGER.debug(f"***********搜索结束***************")

# 批量上传接口
@app.post('/pic-search/pic-upload-syh-batch')
async def upload_images_batch(
        commodity_id: str = Form(...),                 # 文件名（单个）
        milvus_ids: List[str] = Form(...),            # Milvus ID 主键列表
        images: List[UploadFile] = File(...),         # 图片文件列表
        table_name: str = Form('syh'),                # 默认图库名称
        customs_param: Optional[List[str]] = Form(None),  # 图片 UUID 列表
):
    LOGGER.debug(f"*****************syh将批量上传的信息：图库名：{table_name}******************")
    try:
        # 检查参数数量是否一致
        img_len = len(images)

        if len(milvus_ids) != img_len:
            return ResponseModel(status=False, message="milvus_ids 数量必须与 images 一致")

        if customs_param is not None and len(customs_param) != img_len:
            return ResponseModel(status=False, message="customs_param 数量必须与 images 一致")

        # 创建数据库表（如果不存在）
        create_table_syh(table_name, MILVUS_CLI, MYSQL_CLI)

        upload_results = []

        # 遍历每个文件进行上传
        for idx, image in enumerate(images):
            time.sleep(1) 
            milvus_id = int(milvus_ids[idx])
            pic_url = None
            custom_param = customs_param[idx] if customs_param else None

            LOGGER.debug(f"***************开始处理图片：{commodity_id}***************")
            
            # 判断图片是否已上传
            if pic_url is None:
                pic_url = f"{image.filename}{commodity_id}"
            flag = MYSQL_CLI.get_url_id_by_table_name(table_name, pic_url, commodity_id)
            if flag:
                upload_results.append({"commodity_id": commodity_id, "status": "已存在此图", "imgId": str(flag)})
                continue  # 跳过已存在的图片

            # 读取图片内容
            img_content = await image.read()
            suffix = os.path.splitext(image.filename)[1] or ".jpg"
            # 上传到 MinIO
            object_name, presigned_url = await upload_image_to_minio(img_content, table_name, suffix)
            LOGGER.debug(f"成功上传图片到minio：{object_name}")

            if object_name is None:
                upload_results.append({"commodity_id": commodity_id, "status": "图片上传失败"})
                continue

            # 保存到临时文件用于特征提取
            temp_img_path = os.path.join(UPLOAD_PATH, f"temp_{uuid.uuid4().hex}.jpg")
            with open(temp_img_path, "wb") as f:
                f.write(img_content)

            try:
                img_id, img_uuid = do_upload_syh(
                    commodity_id, milvus_id, table_name, object_name, custom_param, pic_url,
                    MODEL, MILVUS_CLI, MYSQL_CLI, temp_img_path
                )
                if img_id is None:
                    upload_results.append({"commodity_id": commodity_id, "status": "上传图片失败"})
                    continue

                LOGGER.debug(f"**************成功上传！**************")
                upload_results.append({
                    "commodity_id": commodity_id, 
                    "status": "成功上传图片", 
                    "imgId": str(img_id), 
                    "imgUuid": str(img_uuid)
                })
            finally:
                if os.path.exists(temp_img_path):
                    os.remove(temp_img_path)
        return ResponseModel(
            status=True,
            message="批量上传处理完成",
            data={
                "total": len(upload_results),
                "results": upload_results
            }
)
    except Exception as e:
        LOGGER.error(e)
        return ResponseModel(status=False, message=str(e))

# 健康检测接口
@app.post('/pic-search/pic-health-syh')
async def get_health():
    try:
        MILVUS_CLI.test_connection
        return ResponseModel(status=True, message="系统健康，连接正常")
    except Exception as e:
        LOGGER.debug(f"Health check error: {e}")
        return ResponseModel(status=False, message=f"系统异常: {str(e)}")
if __name__ == '__main__':
    print("===========图搜系统已启动=============")
    #uvicorn.run(app=app, host='0.0.0.0', port=5000)
