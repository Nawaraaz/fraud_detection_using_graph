"""
Build neighbor index from edges parquet parts.
Output: neighbors_part_*.parquet with columns: node, neighbors (list of ints)
"""
import argparse
import os
import pandas as pd
from src.utils import list_parquet_files

def build_neighbor_index(edges_dir, out_dir, max_rows=None):
    os.makedirs(out_dir, exist_ok=True)
    files = list_parquet_files(edges_dir)
    neigh = {}
    total = 0
    for f in files:
        df = pd.read_parquet(f)
        if max_rows:
            df = df.head(max_rows)
        for _, r in df.iterrows():
            s = int(r['src']); d = int(r['dst'])
            neigh.setdefault(s, set()).add(d)
            neigh.setdefault(d, set()).add(s)
            total += 1
    rows = []
    part = 0
    for node, nbs in neigh.items():
        rows.append({'node': int(node), 'neighbors': list(nbs)})
        if len(rows) >= 100000:
            out_path = os.path.join(out_dir, f'neighbors_part_{part:04d}.parquet')
            pd.DataFrame(rows).to_parquet(out_path, index=False)
            print('wrote', out_path)
            rows = []
            part += 1
    if rows:
        out_path = os.path.join(out_dir, f'neighbors_part_{part:04d}.parquet')
        pd.DataFrame(rows).to_parquet(out_path, index=False)
        print('wrote', out_path)
    print('neighbor index built; unique nodes:', len(neigh), 'edges processed:', total)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--edges', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--max-rows', type=int, default=None)
    args = parser.parse_args()
    build_neighbor_index(args.edges, args.out, args.max_rows)
