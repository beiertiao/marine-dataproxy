import time
import sys

print("0. 开始执行", flush=True)

# 原有 import
import dask
import s3fs
import zarr
import os
import pandas as pd
import xarray as xr

print("1. 导入完成", flush=True)

# 配置日志，输出详细调试信息
import logging
logging.basicConfig(level=logging.DEBUG)

# 原有配置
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
s3 = s3fs.S3FileSystem(**storage_options)
print("2. S3文件系统初始化完成", flush=True)

# 测试S3连接
try:
    print("2.1 尝试列出zarr桶内容...", flush=True)
    s3.ls(f"s3://{zarr_bucket}/")
    print("2.2 S3连接正常", flush=True)
except Exception as e:
    print(f"2.2 S3连接异常: {e}", flush=True)
    sys.exit(1)

input_local = "WenHai_global_20260315-20260315.nc"
print(f"3. 开始读取NetCDF文件: {input_local}", flush=True)
ds = xr.open_dataset(input_local)
print("4. NetCDF读取完成", flush=True)

ds = ds.assign_coords(time=pd.to_datetime('2026-03-15'))
ds = ds.expand_dims('time')
print("5. 坐标处理完成", flush=True)

chunks = {'time': 1, 'lat': 20, 'lon': 20}
ds_chunked = ds.chunk(chunks)
print("6. 分块设置完成", flush=True)

output_zarr = f"s3://{zarr_bucket}/wenhai/20260316/WenHai_global_20260315-20260315.zarr"
print(f"7. 准备写入Zarr: {output_zarr}", flush=True)

store = s3fs.S3Map(root=output_zarr, s3=s3, create=True)
print("8. S3Map创建完成", flush=True)

task = ds_chunked.to_zarr(store, mode='w', compute=False)
print("9. 任务图构建完成，开始计算...", flush=True)

# 可选：使用单线程调度器，便于调试
# dask.config.set(scheduler='single-threaded')

task.compute()
print("10. 计算完成", flush=True)

print(f"Zarr complete：{output_zarr}")
