# PicSearch — 以图搜图 / 以文搜图服务

PicSearch 是一套基于 **FastAPI** 构建的图片向量检索后端服务，支持「以图搜图」和「以文搜图」两种检索方式。系统使用 **ResNet50** 提取图像高维特征向量、**CLIP** 提取图像/文本低维对齐特征向量，并借助 **Milvus** 向量数据库完成相似度检索，使用 **MySQL** 存储图片元数据、使用 **MinIO** 存储原始图片对象。

## 系统架构

```
                 ┌──────────────────────────────────────────────┐
   客户端 ──────▶ │  FastAPI (webserver, gunicorn + uvicorn)     │
                 │   src/main.py                                │
                 └───────┬───────────────┬──────────────┬──────┘
                         │               │              │
                  ┌──────▼─────┐  ┌──────▼──────┐ ┌─────▼──────┐
                  │  Milvus    │  │   MySQL     │ │   MinIO    │
                  │ 向量检索    │  │  元数据     │ │  图片对象   │
                  └────────────┘  └─────────────┘ └────────────┘
                         ▲
                         │ 特征提取
                  ┌──────┴───────┐
                  │ ResNet50 /   │  (Towhee + timm / OpenAI CLIP)
                  │ CLIP         │
                  └──────────────┘
```

基础设施（Milvus、etcd、MinIO、MySQL、Attu）通过 `docker-compose.yaml` 一键编排。

## 功能特性

| 接口分类 | 说明 |
| --- | --- |
| 图库管理 | 创建图库（高维 / 低维 CLIP 表）、删除图库、统计图片数量 |
| 图片检索 | 以图搜图（`pic-find`）、以文搜图（`text-find`，中文经翻译 API 转英文后编码） |
| 图片上传 | 文件上传 / URL 上传，自动去重，写入 MinIO + Milvus + MySQL |
| 目录批量加载 | 将服务端某个图片目录批量导入 Minvus / MinIO / MySQL，支持进度查询 |
| 图片删除 | 按 milvus_id 或 commodity_id 删除（同步清理 MinIO、Milvus、MySQL） |
| 分页查询 | 按图库分页获取全部图片记录 |
| 盛禹衡（syh）专用接口 | 指定 milvus_id 上传、批量上传、指定 id 删除等定制接口 |
| 健康检测 | 后端连通性检测 |

## 目录结构

```
PicSearch/
├── docker-compose.yaml      # 基础设施编排（Milvus / etcd / MinIO / MySQL / Attu）
├── docker启动命令.txt        # 单独启动 webserver 容器的命令参考
├── data/
│   └── default-pic-directory/  # 默认图片上传 / 目录加载目录（容器内挂载为 /data）
└── src/
    ├── main.py              # FastAPI 应用入口，定义所有 HTTP 接口
    ├── config.py            # 各中间件连接配置（支持环境变量覆盖）
    ├── requirements.txt     # Python 依赖
    ├── encode.py            # ResNet50 图像特征提取（Towhee + timm res2next50）
    ├── text_encode.py       # CLIP 图像/文本特征提取（ViT-B/32）
    ├── translate.py         # 中文→英文翻译（调用 LibreTranslate API）
    ├── logs.py              # 多进程日志处理器
    ├── milvus_helpers.py    # Milvus 向量库操作封装
    ├── mysql_helpers.py     # MySQL 元数据操作封装
    ├── minio_helpers.py     # MinIO 对象存储操作封装
    ├── badboy_want_rec.py   # 辅助 / 实验脚本
    ├── operations/          # 业务逻辑：upload / search / load / count / drop / delete_by_id / get_all
    ├── clip/                # CLIP 相关模型/代码
    ├── cedict/              # 中文词典资源
    ├── models/              # 模型目录
    ├── logs/                # 运行日志输出目录
    └── tmp/                 # 临时目录（目录加载进度缓存等）
```

## 技术栈

- **Web 框架**：FastAPI + Gunicorn（uvicorn worker）
- **向量数据库**：Milvus v2.3.5（standalone）
- **关系数据库**：MySQL 8.0
- **对象存储**：MinIO（S3 兼容）
- **图像特征**：ResNet50（经 Towhee + `timm` 的 `res2next50`）
- **图文特征**：OpenAI CLIP（`ViT-B/32`），用于文本检索与低维向量表
- **依赖库**：`pymilvus`、`pymysql`、`minio`、`torch`、`torchvision`、`towhee`、`jieba`、`Pillow`、`opencv-python`、`diskcache` 等

## 环境准备

### 1. 启动基础设施

在项目根目录执行（需安装 Docker 与 docker-compose）：

```bash
docker-compose up -d
```

该命令会启动以下服务：

| 服务 | 镜像 | 容器内端口 | 宿主机端口 |
| --- | --- | --- | --- |
| etcd | quay.io/coreos/etcd:v3.5.5 | 2379 | 2379 |
| minio | minio/minio:RELEASE.2023-03-20 | 9000 / 9001 | 9000 / 9001 |
| standalone (Milvus) | milvusdb/milvus:v2.3.5 | 19530 / 9091 | 19530 / 9091 |
| mysql | mysql:8.0 | 3306 | 3306 |
| webserver | milvusbootcamp/img-search-server:2.2.10 | 8000 | 5000 |
| attu | zilliz/attu:v2.3.6 | 3000 | 8100 |

- 数据持久化目录：`./volumes/{etcd,minio,milvus,mysql}`
- 代码与数据挂载：`./src → /app/src`、`./data → /data`
- Milvus 可视化管理：浏览器访问 `http://<宿主机IP>:8100`（Attu）

> 注意：`docker-compose.yaml` 与 `config.py` 中的 IP（如 `192.168.24.6`）、密码等为示例内网配置，实际部署请按需修改或使用环境变量覆盖。

### 2. 仅启动后端（替代方式）

参考 `docker启动命令.txt`，可直接运行 webserver 容器：

```bash
docker run -d \
  --name img-search-webserver \
  --network app_net \
  -v /data/dev-code/PicSearch/src:/app/src \
  -v /data/dev-code/PicSearch/data:/data \
  -p 5000:8000 \
  --restart always \
  milvusbootcamp/img-search-server:2.2.10 \
  bash -c "pip install --no-cache-dir -r /app/src/requirements.txt && \
  gunicorn -w 6 -k uvicorn.workers.UvicornWorker --threads 2 --bind 0.0.0.0:8000 main:app"
```

### 3. 本地开发运行（可选）

```bash
cd src
pip install -r requirements.txt
# 配置 config.py 中的连接信息（或设置环境变量）
gunicorn -w 6 -k uvicorn.workers.UvicornWorker --threads 2 --bind 0.0.0.0:8000 main:app
```

服务启动后默认监听 `0.0.0.0:8000`（容器内），对外映射为 `5000`。

## 配置说明

所有连接参数集中在 `src/config.py`，均支持通过环境变量覆盖：

| 配置项 | 环境变量 | 默认值 | 说明 |
| --- | --- | --- | --- |
| Milvus 地址 | `MILVUS_HOST` / `MILVUS_PORT` | 192.168.24.6 / 19530 | 向量库连接 |
| 向量维度 | `VECTOR_DIMENSION` | 2048 | ResNet50 特征维度 |
| 距离度量 | `METRIC_TYPE` | L2 | 索引度量类型 |
| 默认表 | `DEFAULT_TABLE` | milvus_img_search | 默认图库名 |
| TopK | `TOP_K` | 10 | 默认返回相似结果数 |
| MySQL | `MYSQL_HOST` / `MYSQL_PORT` / `MYSQL_USER` / `MYSQL_PWD` / `MYSQL_DB` | 见 config.py | 元数据连接 |
| 上传路径 | `UPLOAD_PATH` | /data/default-pic-directory | 临时文件 / 加载目录 |
| MinIO | `MINIO_HOST` / `MINIO_PORT` / `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` / `MINIO_BUCKET_NAME` / `MINIO_SECURE` | 见 config.py | 对象存储 |

## 主要 API

所有接口路径前缀为 `/pic-search/`，统一返回结构：

```json
{
  "status": true,
  "message": "成功搜索图片",
  "data": { "results": [ { "imgId": "12", "similarity": "98.32%", "customsParams": "" } ] }
}
```

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/pic-search/get-img` | 根据 imgId + 表名获取图片二进制内容 |
| GET | `/pic-search/load-directory-progress` | 查询目录加载进度 |
| POST | `/pic-search/load-directory-minio` | 将服务端子目录图片批量加载入库 |
| POST | `/pic-search/pic-upload` | 上传图片（文件或 URL），可启用 CLIP 低维表 |
| POST | `/pic-search/pic-find` | 以图搜图 |
| POST | `/pic-search/text-find` | 以文搜图（需对应 `_ld` 低维表） |
| POST | `/pic-search/pic-count` | 统计图库图片数量 |
| POST | `/pic-search/pic-table-data-destroy` | 删除整个图库 |
| DELETE | `/pic-search/pic-delete` | 按 milvus_id 删除图片 |
| GET | `/pic-search/pic-data-page` | 图库分页查询 |
| POST | `/pic-search/pic-upload-syh` | 盛禹衡：指定 id 上传 |
| DELETE | `/pic-search/pic-delete-syh` | 盛禹衡：按 commodity_id 删除 |
| DELETE | `/pic-search/pic-delete-one-syh` | 盛禹衡：按 milvus_id 删除 |
| POST | `/pic-search/pic-find-syh` | 盛禹衡：以图搜图 |
| POST | `/pic-search/text-find-syh` | 盛禹衡：以文搜图 |
| POST | `/pic-search/pic-upload-syh-batch` | 盛禹衡：批量上传 |
| POST | `/pic-search/pic-health-syh` | 健康检测 |

### 以图搜图示例

```bash
curl -X POST "http://<host>:5000/pic-search/pic-find" \
  -F "image=@query.jpg" \
  -F "table_name=my_gallery" \
  -F "topk=10"
```

### 以文搜图示例

```bash
curl -X POST "http://<host>:5000/pic-search/text-find" \
  -F "query_text=一只橘色的猫" \
  -F "table_name=my_gallery" \
  -F "topk=10"
```

> 文本检索依赖 `translate.py` 调用的翻译服务（默认 `http://192.168.24.6:5001/translate`，LibreTranslate），需自行部署；翻译失败时回退为原文。

## 数据流程

1. **上传**：图片 → MinIO 存储对象 → 本地临时文件 → ResNet50/CLIP 提取特征向量 → 写入 Milvus → 元数据（路径、商品 id 等）写入 MySQL。
2. **检索**：查询图/文 → 提取特征向量 → Milvus 近邻搜索 → 得到 milvus_id 与距离 → 距离换算为相似度百分比 → 通过 MySQL 关联图片对象名 → MinIO 取回图片。

## 注意事项

- 以文搜图需要预先创建对应的 `_ld` 低维向量表（上传时开启 `enable_low_dimension`），否则接口会返回「表不存在」。
- 相似度由 L2 距离换算（`1/(1+distance)*100`），低于 40% 的结果会被置为 0。
- 上传接口对相同 `raw_url + commodity_id` 组合做去重。
- 服务默认开启 CORS（`allow_origins=["*"]`），生产环境请收紧。
- 日志输出至 `src/logs/`，按天滚动；`diskcache` 进度缓存位于 `src/tmp/`。

## 许可证

内部项目，许可证以实际约定为准。
