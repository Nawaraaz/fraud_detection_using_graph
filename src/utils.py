"""
Utilities: IDMap, parquet helpers.
"""
import sqlite3
import os
import pandas as pd

class IDMap:
    """
    Simple SQLite-backed id map to persist raw_id -> node_id mapping.
    """
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        cur = self.conn.cursor()
        cur.execute("CREATE TABLE IF NOT EXISTS id_map(raw_id TEXT PRIMARY KEY, node_id INTEGER)")
        cur.execute("CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT)")
        self.conn.commit()

    def get(self, raw_id):
        cur = self.conn.cursor()
        row = cur.execute("SELECT node_id FROM id_map WHERE raw_id=?", (str(raw_id),)).fetchone()
        return row[0] if row else None

    def get_or_create(self, raw_id):
        cur = self.conn.cursor()
        row = cur.execute("SELECT node_id FROM id_map WHERE raw_id=?", (str(raw_id),)).fetchone()
        if row:
            return row[0]
        cur_count = cur.execute("SELECT COUNT(*) FROM id_map").fetchone()[0]
        node_id = cur_count
        cur.execute("INSERT INTO id_map(raw_id,node_id) VALUES(?,?)", (str(raw_id), node_id))
        self.conn.commit()
        return node_id

    def close(self):
        self.conn.close()

def list_parquet_files(folder: str):
    import glob
    return sorted(glob.glob(os.path.join(folder, '*.parquet')))

def read_parquet(path, columns=None):
    try:
        import pyarrow.parquet as pq
        return pq.read_table(path, columns=columns).to_pandas()
    except Exception:
        return pd.read_parquet(path, columns=columns)
