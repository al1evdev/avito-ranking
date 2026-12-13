"""Шаг 1. Читает data/train.csv.gz и data/test.csv.gz и сохраняет их в быстрый формат parquet."""
import time
import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq

DATA = "data"
STRING_COLS = ["search_id", "item_id", "query", "title", "location_id"]

t = time.time()
for name in ["train", "test"]:
    opts = pc.ConvertOptions(column_types={c: pa.string() for c in STRING_COLS})
    table = pc.read_csv(f"{DATA}/{name}.csv.gz", convert_options=opts)
    pq.write_table(table, f"{DATA}/{name}.parquet")
    print(name, table.num_rows, "строк", round(time.time() - t), "с", flush=True)