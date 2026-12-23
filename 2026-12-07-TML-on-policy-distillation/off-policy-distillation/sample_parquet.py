"""Sample and print a few rows from a parquet file without reading the whole file.

For speed it picks one random row group and reads only the first batch of `n`
rows from it, instead of loading the entire parquet file into memory.
"""

import argparse
import json
import random

import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description="Print random rows from a parquet file")
    parser.add_argument("path", help="Path to the parquet file")
    parser.add_argument("-n", type=int, default=3, help="Number of rows to sample")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--max-chars", type=int, default=34000, help="Max chars per value")
    parser.add_argument("--columns", nargs="+", default=None, help="Columns to read/print")
    args = parser.parse_args()

    pf = pq.ParquetFile(args.path)
    meta = pf.metadata
    rng = random.Random(args.seed)

    # Pick a row group uniformly over rows, then a random window inside it.
    target = rng.randrange(meta.num_rows)
    offset, rg = 0, 0
    for rg in range(meta.num_row_groups):
        if target < offset + meta.row_group(rg).num_rows:
            break
        offset += meta.row_group(rg).num_rows
    group_rows = meta.row_group(rg).num_rows
    batch_size = max(1, min(args.n, group_rows))

    batches = pf.iter_batches(batch_size=batch_size, row_groups=[rg], columns=args.columns)
    batch = next(batches)
    rows = batch.to_pylist()
    names = args.columns or list(rows[0].keys())
    first_row = offset

    print(f"{args.path}: {meta.num_rows} rows, row_group={rg}, columns={names}")
    for i, row in enumerate(rows):
        print(f"\n===== row {first_row + i} =====")
        for key in names:
            text = json.dumps(row[key], ensure_ascii=False, default=str)
            if len(text) > args.max_chars:
                text = text[: args.max_chars] + "..."
            print(f"--- {key}: {text}")


if __name__ == "__main__":
    main()
