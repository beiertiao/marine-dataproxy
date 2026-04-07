#!/usr/bin/env python3
"""
提取 Zarr 数据集的 chunk 时空范围元数据，并存储到 PostGIS 中。
支持多变量、动态维度识别、坐标变量读取及 chunk 遍历。
"""

import json
import logging
from itertools import product

import numpy as np
import pandas as pd
import xarray as xr
import s3fs
import psycopg2
from shapely.geometry import box
from psycopg2.extras import execute_values

# ========== 日志配置 ==========
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ========== 数据库连接 ==========
logger.info("正在连接 PostgreSQL 数据库...")
try:
    conn = psycopg2.connect(
        host="10.253.28.113",
        database="zarr_index",
        user="postgres",
        password="postgres"
    )
    conn.autocommit = False  # 手动控制事务
    cur = conn.cursor()
    logger.info("数据库连接成功")
except Exception as e:
    logger.error(f"数据库连接失败: {e}")
    raise

# ========== 配置 ==========
endpoint = 'http://10.252.77.65:29899'
key = 'user1234'
secret = 'user1234'

storage_options = {
    'key': key,
    'secret': secret,
    'client_kwargs': {'endpoint_url': endpoint}
}

nc_bucket = "ocean"
zarr_bucket = "zarr"
ZARR_PATH = f"s3://{zarr_bucket}/wenhai/20260316/WenHai_global_20260315-20260315.zarr"
DATASET_NAME = "wenhai_global_20260315"
COORD_VARS = {'depth', 'lat', 'lon', 'time'}

logger.info(f"配置: S3_BUCKET={zarr_bucket}, ZARR_PATH={ZARR_PATH}, DATASET_NAME={DATASET_NAME}")

# ========== 获取或创建 dataset_id ==========
logger.info("检查数据集是否存在...")
try:
    cur.execute("SELECT id FROM datasets WHERE name = %s", (DATASET_NAME,))
    row = cur.fetchone()
    if row:
        dataset_id = row[0]
        logger.info(f"数据集已存在，ID={dataset_id}")
    else:
        logger.info("数据集不存在，创建新记录...")
        cur.execute(
            "INSERT INTO datasets (name, zarr_path) VALUES (%s, %s) RETURNING id",
            (DATASET_NAME, ZARR_PATH)
        )
        dataset_id = cur.fetchone()[0]
        conn.commit()
        logger.info(f"数据集创建成功，ID={dataset_id}")
except Exception as e:
    logger.error(f"处理数据集元数据时出错: {e}")
    conn.rollback()
    raise

# ========== 使用 xarray 打开 Zarr 数据集 ==========
logger.info(f"正在使用 xarray 打开 Zarr 存储: {ZARR_PATH}")
try:
    s3 = s3fs.S3FileSystem(**storage_options)
    store = s3fs.S3Map(root=ZARR_PATH, s3=s3, create=False)
    ds_xr = xr.open_zarr(store, decode_times=True, decode_coords=True)
    logger.info(f"成功打开数据集，包含变量: {list(ds_xr.data_vars.keys())}, 坐标: {list(ds_xr.coords.keys())}")
except Exception as e:
    logger.error(f"打开 Zarr 数据集失败: {e}")
    raise

# ========== 提取坐标信息 ==========
logger.info("正在提取坐标变量...")
coords = {}
for coord_name in COORD_VARS:
    if coord_name in ds_xr.coords:
        coords[coord_name] = ds_xr[coord_name].values
        logger.info(f"坐标 {coord_name} 形状: {coords[coord_name].shape}")
    else:
        logger.warning(f"坐标变量 {coord_name} 不存在")

if 'time' in coords:
    time_raw = coords['time']
    time_dt = []
    for t in time_raw:
        if isinstance(t, np.datetime64):
            time_dt.append(pd.Timestamp(t).to_pydatetime())
        else:
            time_dt.append(pd.Timestamp(t).to_pydatetime())
    logger.info(f"时间范围: {time_dt[0]} ~ {time_dt[-1]}")
else:
    logger.error("缺少 time 坐标，无法继续")
    raise ValueError("Missing time coordinate")

# ========== 处理每个数据变量 ==========
data_vars = list(ds_xr.data_vars.keys())
logger.info(f"发现数据变量: {data_vars}")

for var_name in data_vars:
    logger.info(f"\n{'='*60}\n开始处理变量: {var_name}")
    try:
        da = ds_xr[var_name]
        dims = da.dims
        shape = da.shape
        
        # 获取分块信息
        if hasattr(da, 'chunks') and da.chunks is not None:
            chunks = da.chunks
            chunk_sizes = []
            for c in chunks:
                if isinstance(c, tuple):
                    chunk_sizes.append(c[0])  # 假设均匀分块
                else:
                    chunk_sizes.append(c)
        else:
            chunk_sizes = list(shape)
            logger.warning(f"变量 {var_name} 没有分块信息，将整个数组视为一个 chunk")
        
        chunk_counts = [(shape[i] + chunk_sizes[i] - 1) // chunk_sizes[i] for i in range(len(shape))]
        total_chunks = np.prod(chunk_counts)
        logger.info(f"变量信息: 形状={shape}, 分块大小={chunk_sizes}, 维度={dims}, 总chunk数={total_chunks}")
        
        # 定位维度索引
        try:
            time_dim_idx = dims.index('time')
        except ValueError:
            logger.warning(f"变量 {var_name} 不含 time 维度，跳过")
            continue
        try:
            lat_dim_idx = dims.index('lat')
            lon_dim_idx = dims.index('lon')
        except ValueError:
            logger.warning(f"变量 {var_name} 不含空间维度 (lat/lon)，跳过")
            continue
        
        lat_coord = coords['lat']
        lon_coord = coords['lon']
        
        inserted = 0
        error_count = 0
        batch_records = []
        BATCH_SIZE = 100
        
        # 生成所有 chunk 索引组合
        for idx in product(*[range(c) for c in chunk_counts]):
            try:
                # 计算切片
                slices = []
                for dim_i, chunk_idx in enumerate(idx):
                    start = chunk_idx * chunk_sizes[dim_i]
                    stop = min(start + chunk_sizes[dim_i], shape[dim_i])
                    slices.append(slice(start, stop))
                
                # 时间范围
                time_slice = slices[time_dim_idx]
                t_start = time_dt[time_slice.start] if time_slice.start < len(time_dt) else None
                t_end = time_dt[time_slice.stop - 1] if time_slice.stop - 1 < len(time_dt) else None
                if t_start is None or t_end is None:
                    logger.warning(f"chunk {idx} 时间范围无效，跳过")
                    continue
                
                # 空间范围
                lat_slice = slices[lat_dim_idx]
                lon_slice = slices[lon_dim_idx]
                lat_vals = lat_coord[lat_slice]
                lon_vals = lon_coord[lon_slice]
                min_lon, max_lon = lon_vals.min(), lon_vals.max()
                min_lat, max_lat = lat_vals.min(), lat_vals.max()
                geom = box(min_lon, min_lat, max_lon, max_lat)
                
                # 其他维度（如 depth）
                extra_dims = {}
                for other_dim in set(dims) - {'time', 'lat', 'lon'}:
                    if other_dim in coords:
                        dim_idx = dims.index(other_dim)
                        dim_slice = slices[dim_idx]
                        dim_vals = coords[other_dim][dim_slice]
                        extra_dims[other_dim] = [float(dim_vals.min()), float(dim_vals.max())]
                
                chunk_key = '.'.join(str(i) for i in idx)
                chunk_id = f"{DATASET_NAME}_{var_name}_{chunk_key}"
                chunk_path = f"{var_name}/{chunk_key}"
                
                record = (
                    dataset_id, var_name, chunk_id, geom.wkt,
                    t_start, t_end, json.dumps(extra_dims), chunk_path
                )
                batch_records.append(record)
                inserted += 1
                
                # 批量提交
                if len(batch_records) >= BATCH_SIZE:
                    insert_sql = """
                        INSERT INTO chunks (dataset_id, variable, chunk_id, geom, time_range, extra_dims, chunk_path)
                        VALUES %s
                        ON CONFLICT (chunk_id) DO UPDATE SET
                            geom = EXCLUDED.geom,
                            time_range = EXCLUDED.time_range,
                            extra_dims = EXCLUDED.extra_dims,
                            updated_at = NOW()
                    """
                    try:
                        execute_values(cur, insert_sql, batch_records,
                                       template="(%s, %s, %s, ST_GeomFromText(%s, 4326), tstzrange(%s, %s, '[)'), %s, %s)")
                        conn.commit()
                        logger.info(f"变量 {var_name}: 已提交 {inserted}/{total_chunks} 条记录")
                        batch_records.clear()
                    except Exception as e:
                        logger.error(f"批量插入失败: {e}")
                        conn.rollback()
                        # 清空批次，跳过这批记录（或者可以选择重试，这里简单跳过）
                        batch_records.clear()
                        # 重新开始事务
                        conn.commit()
                        
            except Exception as e:
                error_count += 1
                logger.error(f"处理 chunk {idx} 时出错: {e}")
                continue
        
        # 提交剩余记录
        if batch_records:
            insert_sql = """
                INSERT INTO chunks (dataset_id, variable, chunk_id, geom, time_range, extra_dims, chunk_path)
                VALUES %s
                ON CONFLICT (chunk_id) DO UPDATE SET
                    geom = EXCLUDED.geom,
                    time_range = EXCLUDED.time_range,
                    extra_dims = EXCLUDED.extra_dims,
                    updated_at = NOW()
            """
            try:
                execute_values(cur, insert_sql, batch_records,
                               template="(%s, %s, %s, ST_GeomFromText(%s, 4326), tstzrange(%s, %s, '[)'), %s, %s)")
                conn.commit()
                logger.info(f"变量 {var_name}: 最终提交 {len(batch_records)} 条记录")
            except Exception as e:
                logger.error(f"最终批量插入失败: {e}")
                conn.rollback()
        
        logger.info(f"变量 {var_name} 处理完成: 成功 {inserted}, 失败 {error_count}")
        
    except Exception as e:
        logger.error(f"处理变量 {var_name} 时发生严重错误: {e}")
        conn.rollback()
        continue

# ========== 关闭连接 ==========
logger.info("所有变量处理完毕，关闭数据库连接")
cur.close()
conn.close()
logger.info("脚本执行结束")
