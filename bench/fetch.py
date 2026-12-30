"""Download MT-Bench votes, and from the Arena set only the votes and the length and formatting counts (no conversations)."""

import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parent.parent / "data"
MT = "https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/resolve/f7d2896d2cc5d80f8b55c2bbc722613555233c25/data/"
ARENA = "https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k/resolve/main/data/train-{:05d}-of-00007.parquet"
COLUMNS = ["evaluation_session_id", "model_a", "model_b", "winner", "conv_metadata"]

def votes(i):
    """Read a few small columns by range request, so the conversations are never downloaded."""
    with fsspec.open(ARENA.format(i), cache_type="none").open() as f:
        table = pq.ParquetFile(f, pre_buffer=True).read(columns=COLUMNS)
    print("file", i, table.num_rows, "votes", flush=True)
    return table


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name, file in (("human", "human-00000-of-00001-25f4910818759289.parquet"), ("gpt4", "gpt4_pair-00000-of-00001-c0b431264a82ddc0.parquet")):
        if not (DATA / f"{name}.parquet").exists():
            urllib.request.urlretrieve(MT + file, DATA / f"{name}.parquet")
    with ThreadPoolExecutor(3) as pool:
        parts = list(pool.map(votes, range(7)))
    pq.write_table(pa.concat_tables(parts), DATA / "arena.parquet")
