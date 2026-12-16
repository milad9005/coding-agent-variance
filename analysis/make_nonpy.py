"""Write runs.csv/features.csv for the non-Python tasks of multilingual_2026_07.
Usage: make_nonpy.py "<parquet glob>" <in_dir> <out_dir>"""
import csv, glob, os, sys
import pyarrow.parquet as pq
csv.field_size_limit(sys.maxsize)
lang = {}
for f in glob.glob(sys.argv[1]):
    t = pq.read_table(f, columns=["instance_id", "programming_language"])
    lang.update(zip(*(t.column(i).to_pylist() for i in range(2))))
os.makedirs(sys.argv[3], exist_ok=True)
for name in ("runs.csv", "features.csv"):
    rows = list(csv.DictReader(open(os.path.join(sys.argv[2], name))))
    with open(os.path.join(sys.argv[3], name), "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader()
        w.writerows(r for r in rows if lang.get(r["instance_id"]) != "python")
