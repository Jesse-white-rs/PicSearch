import sys
from config import MILVUS_HOST, MILVUS_PORT, VECTOR_DIMENSION, METRIC_TYPE
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
from logs import LOGGER


class MilvusHelper:
    """
     向量数据库操作类
    """
    # 初始化 MilvusHelper 类并建立与 Milvus 服务器的连接
    def __init__(self):
        try:
            self.collection = None
            connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
            LOGGER.debug(f"Successfully connect to Milvus with IP:{MILVUS_HOST} and PORT:{MILVUS_PORT}")
        except Exception as e:
            LOGGER.error(f"Failed to connect Milvus: {e}")
    # 测试连接
    def test_connection(self):
        try:
            self.collection = None
            connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
            LOGGER.debug(f"成功建立milvus连接:{MILVUS_HOST} and PORT:{MILVUS_PORT}")
        except Exception as e:
            LOGGER.error(f"连接Milvus失败: {e}")

    # 设置当前操作的集合
    def set_collection(self, collection_name):
        try:
            self.collection = Collection(name=collection_name)
        except Exception as e:
            LOGGER.error(f"Failed to set collection in Milvus: {e}")
            

    # 检查 Milvus 中是否存在指定的集合
    def has_collection(self, collection_name):
        try:
            return utility.has_collection(collection_name)
        except Exception as e:
            LOGGER.error(f"Failed to get collection info to Milvus: {e}")
            

    # 创建 Milvus 集合
    def create_collection(self, collection_name):
        try:
            field1 = FieldSchema(name="id", dtype=DataType.INT64, description="int64", is_primary=True, auto_id=True)
            field2 = FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, description="float vector",
                                    dim=VECTOR_DIMENSION, is_primary=False)
            schema = CollectionSchema(fields=[field1, field2], description="collection description")
            self.collection = Collection(name=collection_name, schema=schema)
            return True
        except Exception as e:
            LOGGER.error(f"Failed create collection in Milvus: {e}")

    # 为文本搜索创建集合  不自增
    def create_collection_for_text_search(self, collection_name):
        try:
            field1 = FieldSchema(name="id", dtype=DataType.INT64, description="int64", is_primary=True, auto_id=False)
            field2 = FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, description="float vector",
                                    dim=512, is_primary=False)
            schema = CollectionSchema(fields=[field1, field2], description="collection description")
            self.collection = Collection(name=collection_name, schema=schema)
            embedding_dim = self.collection.schema.fields[1].params["dim"]  # Get the dimension of 'embedding'
            return True
        except Exception as e:
            LOGGER.error(f"Failed create collection in Milvus: {e}")

    # 为文本搜索创建集合  自动生成ID
    def create_collection_for_text_search_autoid(self, collection_name):
        try:
            field1 = FieldSchema(name="id", dtype=DataType.INT64, description="int64", is_primary=True, auto_id=True)
            field2 = FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, description="float vector",
                                    dim=512, is_primary=False)
            schema = CollectionSchema(fields=[field1, field2], description="collection description")
            self.collection = Collection(name=collection_name, schema=schema)
            embedding_dim = self.collection.schema.fields[1].params["dim"]  # Get the dimension of 'embedding'
            return True
        except Exception as e:
            LOGGER.error(f"Failed create collection in Milvus: {e}")   

    # 创建 Milvus 集合 不自动生成ID
    def create_collection_no_autoid(self, collection_name):
        try:
            field1 = FieldSchema(name="id", dtype=DataType.INT64, description="int64", is_primary=True, auto_id=False)
            field2 = FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, description="float vector",
                                    dim=VECTOR_DIMENSION, is_primary=False)
            schema = CollectionSchema(fields=[field1, field2], description="collection description")
            self.collection = Collection(name=collection_name, schema=schema)
            return True
        except Exception as e:
            LOGGER.error(f"Failed create collection in Milvus: {e}")

    # 插入向量数据到 Milvus 集合  
    def insert(self, collection_name, vectors, batch_size=100):
        try:
            self.set_collection(collection_name)
            ids = []
            # 分批插入
            for i in range(0, len(vectors), batch_size):
                batch_vectors = vectors[i:i + batch_size]  # 获取当前批次
                data = [batch_vectors]
                mr = self.collection.insert(data)
                ids.extend(mr.primary_keys)  # 将当前批次的插入ID添加到ids列表
            return ids
        except Exception as e:
            LOGGER.error(f"Failed to insert data to Milvus: {e}")
            
    # 插入向量数据到 Milvus 集合 通过指定ID
    # 插入向量数据到 Milvus 集合 通过指定ID
    def insert_by_id(self, collection_name, vectors, ids,batch_size=100):
        try:
            self.set_collection(collection_name)
            # 分批插入
            for i in range(0, len(vectors), batch_size):
                batch_vectors = vectors[i:i + batch_size]  # 获取当前批次
                batch_ids = ids[i:i + batch_size]  # 获取当前批次的 ID
                # 确保向量数据是列表格式（处理numpy array）
                processed_vectors = []
                for vec in batch_vectors:
                    if hasattr(vec, 'tolist'):
                        processed_vectors.append(vec.tolist())  # 将numpy array转换为列表
                    else:
                        processed_vectors.append(vec)
                
                # 正确的Milvus数据格式：每个字段对应一个列表的列表
                # 对于单条数据，需要将每个字段包装成列表的列表格式
                if not isinstance(batch_ids, list):
                    batch_ids = [batch_ids]
                if not isinstance(processed_vectors, list):
                    processed_vectors = [processed_vectors]
                
                # 转换ID为正确的数据类型（INT64）
                converted_ids = []
                for id_val in batch_ids:
                    if isinstance(id_val, str):
                        try:
                            converted_ids.append(int(id_val))  # 字符串转整数
                        except ValueError:
                            LOGGER.error(f"无法将ID转换为整数: {id_val}")
                            raise
                    else:
                        converted_ids.append(id_val)
                
                # 正确的Milvus数据格式：每个字段对应一个列表
                data = [converted_ids, processed_vectors]
                LOGGER.debug(f"准备插入的数据格式: ID数量={len(converted_ids)}, 向量数量={len(processed_vectors)}")
                LOGGER.debug(f"数据类型: ID类型={type(converted_ids[0]) if converted_ids else 'empty'}, 向量类型={type(processed_vectors[0]) if processed_vectors else 'empty'}")
                mr = self.collection.insert(data)
            return ids
        except Exception as e:
            
            LOGGER.error(f"Failed to insert data to Milvus: {e}")

    # 创建索引
    def create_index(self, collection_name):
        try:
            self.set_collection(collection_name)
            default_index = {"metric_type": METRIC_TYPE, "index_type": "IVF_FLAT", "params": {"nlist": 2048}}
            status = self.collection.create_index(field_name="embedding", index_params=default_index)
            if not status.code:
                return status
            else:
                raise Exception(status.message)
        except Exception as e:
            LOGGER.error(f"Failed to create index: {e}")

    # 为文本搜索创建索引
    def create_index_for_text_search(self, collection_name):
        try:
            self.set_collection(collection_name)
            default_index = {"metric_type": METRIC_TYPE, "index_type": "IVF_FLAT", "params": {"nlist": 512}}
            status = self.collection.create_index(field_name="embedding", index_params=default_index)
            if not status.code:
                return status
            else:
                raise Exception(status.message)
        except Exception as e:
            LOGGER.error(f"Failed to create index: {e}")
          
    # 删除集合
    def delete_collection(self, collection_name):
        try:
            self.set_collection(collection_name)
            self.collection.drop()
            return True
        except Exception as e:
            LOGGER.error(f"Failed to drop collection: {e}")

    # 搜索向量
    def search_vectors(self, collection_name, vectors, top_k):
        try:
            self.set_collection(collection_name)
            self.collection.load()
            search_params = {"metric_type": METRIC_TYPE, "params": {"nprobe": 16}}
            res = self.collection.search(vectors, anns_field="embedding", param=search_params, limit=top_k)
            return res
        except Exception as e:
            LOGGER.error(f"Failed to search vectors in Milvus: {e}")
            sys.exit(1)

    # 统计集合中的向量数量
    def count(self, collection_name):
        try:
            self.set_collection(collection_name)
            self.collection.flush()
            num = self.collection.num_entities
            return num
        except Exception as e:
            LOGGER.error(f"Failed to count vectors in Milvus: {e}")
            sys.exit(1)

    # 通过ID删除实体
    def delete_entity_by_id(self, collection_name, id):
        try:
            self.set_collection(collection_name)
            expr = f'id in [{id}]'
            self.collection.delete(expr)
            return True
        except Exception as e:
            LOGGER.error(f"Failed to delete entity from Milvus: {e}")
            return False

    # 更新向量特征
    def update_feature(self, collection_name, id, new_feature):
        try:
            self.set_collection(collection_name)

            # 删除旧的向量
            expr = f'id in [{id}]'
            self.collection.delete(expr)
            # 插入新的向量
            data = [[new_feature]]
            mr = self.collection.insert(data)
            new_id = mr.primary_keys[0]
            return new_id  # 返回新的id
        except Exception as e:
            LOGGER.error(f"Failed to update feature for entity id: {id} in Milvus: {e}")
            return None