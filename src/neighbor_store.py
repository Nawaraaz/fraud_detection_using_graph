"""
On-disk neighbor store with a small LRU cache.
Used by a custom sampler or inference code to fetch neighbors without loading whole adjacency.
"""
import glob, os, pandas as pd
from functools import lru_cache

class NeighborStore:
    def __init__(self, neighbor_dir):
        self.files = sorted(glob.glob(os.path.join(neighbor_dir,'*.parquet')))
        self.node_to_file = {}
        for f in self.files:
            try:
                df = pd.read_parquet(f, columns=['node'])
                for node in df['node'].values:
                    self.node_to_file[int(node)] = f
            except Exception:
                continue

    @lru_cache(maxsize=64)
    def load_file(self, path):
        df = pd.read_parquet(path)
        d = dict(zip(df['node'].astype(int).tolist(), df['neighbors'].tolist()))
        return d

    def get_neighbors(self, node):
        f = self.node_to_file.get(int(node))
        if not f:
            return []
        d = self.load_file(f)
        return d.get(int(node), [])
