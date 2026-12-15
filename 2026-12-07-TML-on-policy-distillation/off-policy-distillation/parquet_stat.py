import glob
import os
import pyarrow.parquet as pq

files = sorted(glob.glob("/home/chester/Downloads/train-*.parquet"))

for f in files:
    pf = pq.ParquetFile(f)
    metadata = pf.metadata

    print(
        os.path.basename(f),
        "rows:", metadata.num_rows,
        "row_groups:", metadata.num_row_groups,
        "size:", round(os.path.getsize(f) / 1024**2, 2), "MB",
        "uncompressed:",
        round(metadata.serialized_size / 1024**2, 2), "MB"
    )
