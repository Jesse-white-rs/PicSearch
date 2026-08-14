import sys
import os
import uuid
from diskcache import Cache
from concurrent.futures import ThreadPoolExecutor, as_completed
from config import DEFAULT_TABLE
from logs import LOGGER
from milvus_helpers import MilvusHelper
from mysql_helpers import MySQLHelper
from encode import Resnet50


# 获取指定目录下的所有图片文件
def get_image_paths(path):
    pics = []
    for f in os.listdir(path):
        if f.lower().endswith(('.png', '.jpg', '.jpeg')) and not f.startswith('.DS_Store'):
            pics.append(os.path.join(path, f))
    return pics


# 使用 UUID 生成 raw_url
def generate_raw_url(image_path):
    unique_id = str(uuid.uuid4())
    base_url = 'abc'
    return f"{base_url}{unique_id}.jpg"


# 格式化数据为MySQL插入格式
def format_data(ids, names, image_paths):
    data = []
    for i, n, path in zip(ids, names, image_paths):
        raw_url = generate_raw_url(path)
        customs_param = None
        data.append((str(i), n, customs_param, raw_url))
    return data


# 单张图片特征提取（给线程池用）
def process_image(img_path, model):
    try:
        norm_feat = model.resnet50_extract_feat(img_path)
        return img_path, norm_feat
    except Exception as e:
        LOGGER.error(f"Error processing image {img_path}: {e}")
        return None


# 并发提取特征
def extract_features_parallel(img_list, model, max_workers=8):
    feats, names, paths = [], [], []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_img = {executor.submit(process_image, img, model): img for img in img_list}
        for i, future in enumerate(as_completed(future_to_img), 1):
            result = future.result()
            if result:
                img_path, norm_feat = result
                feats.append(norm_feat)
                names.append(img_path.encode())
                paths.append(img_path)
            LOGGER.info(f"Processed {i}/{len(img_list)} images")
    return feats, names, paths




# 执行加载操作到 MinIO
def do_load_to_minio(table_name: str, image_dir: str, model: Resnet50,
                     milvus_client: MilvusHelper, mysql_cli: MySQLHelper, minio_cli,
                     batch_size: int = 100, max_workers: int = 8):
    """
    将本地图片目录加载到 MinIO，并创建 Milvus 索引 & 写入 MySQL
    
    Args:
        table_name: 表名
        image_dir: 本地图片目录路径
        model: ResNet50 模型
        milvus_client: Milvus 客户端
        mysql_cli: MySQL 客户端
        minio_cli: MinIO 客户端 (需实现 upload_image 方法)
        batch_size: 每批插入的图片数量
        max_workers: 特征提取并发线程数
    """
    if not table_name:
        table_name = DEFAULT_TABLE

    try:
        # 确保 Milvus 集合存在
        if not milvus_client.has_collection(table_name):
            milvus_client.create_collection(table_name)
            milvus_client.create_index(table_name)
            LOGGER.info(f"Created Milvus collection and index for table: {table_name}")

        # 确保 MySQL 表存在
        mysql_cli.create_mysql_table(table_name)
        LOGGER.info(f"Created MySQL table for table: {table_name}")

        # 获取所有图片
        image_paths = get_image_paths(image_dir)
        total_images = len(image_paths)
        if total_images == 0:
            LOGGER.warning(f"No images found in directory: {image_dir}")
            return 0
        LOGGER.info(f"Found {total_images} images in directory: {image_dir}")

        # 初始化缓存
        cache = Cache('./tmp')
        cache['total'] = total_images
        cache['current'] = 0

        # 分批并行处理
        for start in range(0, total_images, batch_size):
            batch_paths = image_paths[start:start + batch_size]

            # 提取特征（并发）
            feats, names, paths = extract_features_parallel(batch_paths, model, max_workers=max_workers)

            if feats:
                mysql_data = []
                object_names = []
                raw_urls = []

                # 上传 MinIO
                for img_path in paths:
                    try:
                        with open(img_path, "rb") as f:
                            img_content = f.read()
                        file_extension = os.path.splitext(img_path)[1] or ".jpg"

                        object_name, presigned_url = minio_cli.upload_image(
                            img_content, table_name, file_extension
                        )
                        object_names.append(object_name)

                        customs_param = None
                        raw_url = generate_raw_url(img_path)

                        raw_urls.append(raw_url)
                        LOGGER.info(f"Uploaded to MinIO: {object_name}")

                    except Exception as e:
                        LOGGER.error(f"MinIO upload failed for {img_path}: {e}")
                        continue

                # 插入到 Milvus
                ids = milvus_client.insert(table_name, feats)

                commodity_id = 'default_commodity_id' 
                # 拼接 MySQL 数据
                for milvus_id, obj_name, raw_url in zip(ids, object_names, raw_urls):
                    mysql_data.append((str(milvus_id), obj_name, None, raw_url, commodity_id))

                # 插入 MySQL
                if mysql_data:
                    mysql_cli.load_data_to_mysql(table_name, mysql_data)
                    LOGGER.info(f"Batch inserted {len(mysql_data)} records into Milvus & MySQL")

            # 更新进度
            cache['current'] = min(start + batch_size, total_images)

        LOGGER.info(f"✅ Successfully loaded {total_images} images to MinIO, Milvus, and MySQL for table: {table_name}")
        return total_images

    except Exception as e:
        LOGGER.error(f"Error in do_load_to_minio: {e}")
        raise e
