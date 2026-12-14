# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Extract 262,144 rows per column from pinned ClickBench and NYC taxi files."""

import hashlib
import io
import os
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def read_columns(url, sha256, columns):
    with urllib.request.urlopen(url, timeout=600) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Checksum mismatch for {url}")
    file = pq.ParquetFile(io.BytesIO(data))
    batch = next(file.iter_batches(batch_size=262_144, columns=columns))
    if batch.num_rows != 262_144:
        raise ValueError(f"Insufficient rows in {url}")
    return batch


def main():
    root = Path(os.environ.get("BINNED_BENCH_DATA", ".bench-data"))
    ints = root / "ints"
    floats = root / "floats"
    ints.mkdir(parents=True, exist_ok=True)
    floats.mkdir(parents=True, exist_ok=True)

    # Match PivCo's frame-of-reference integers and first-occurrence dictionary codes.
    columns = [
        "CounterID",
        "EventTime",
        "RegionID",
        "ResolutionWidth",
        "WindowClientWidth",
    ]
    hits = read_columns(
        "https://clickhouse-public-datasets.s3.amazonaws.com/hits_compatible/athena_partitioned/hits_0.parquet",
        "fa134fe101e68324e0de851146fda69624f5cbb707d387141d1c2a88a219a16d",
        columns + ["SearchPhrase"],
    )
    for name in columns:
        values = hits[name].to_numpy().astype(np.int64)
        (values - values.min()).astype("<u8").tofile(ints / f"hits.{name}.u64")
    codes = hits["SearchPhrase"].dictionary_encode().indices
    codes.to_numpy().astype("<u8").tofile(ints / "hits.SearchPhrase.dict.u64")

    columns = ["trip_distance", "fare_amount", "tip_amount", "total_amount"]
    taxi = read_columns(
        "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet",
        "c4d59da7bbc8abaeeeb1727947ee93d9891a71acb42854bd80db1571b2030510",
        columns,
    )
    for name in columns:
        taxi[name].to_numpy().astype("<f8").tofile(floats / f"taxi.{name}.f64")


if __name__ == "__main__":
    main()
