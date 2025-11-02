"""
Compute basic node aggregates by scanning edge parts:
- tx_count, tx_sum, avg_amount
Outputs node_features.parquet with 'node' column.
"""
import argparse
import os
import pandas as pd
from src.utils import list_parquet_files

def compute_aggregates(edges_dir, out_path):
    files = list_parquet_files(edges_dir)
    stats = {}
    for f in files:
        df = pd.read_parquet(f)
        gsrc = df.groupby('src')['amount'].agg(['count','sum']).reset_index()
        for _, r in gsrc.iterrows():
            nid = int(r['src'])
            if nid not in stats:
                stats[nid] = {'tx_count':0, 'tx_sum':0.0}
            stats[nid]['tx_count'] += int(r['count'])
            stats[nid]['tx_sum'] += float(r['sum'])
        gdst = df.groupby('dst')['amount'].agg(['count','sum']).reset_index()
        for _, r in gdst.iterrows():
            nid = int(r['dst'])
            if nid not in stats:
                stats[nid] = {'tx_count':0, 'tx_sum':0.0}
            stats[nid]['tx_count'] += int(r['count'])
            stats[nid]['tx_sum'] += float(r['sum'])
    rows = []
    for nid, v in stats.items():
        tx_count = v['tx_count']
        tx_sum = v['tx_sum']
        avg = tx_sum/tx_count if tx_count>0 else 0.0
        rows.append({'node': nid, 'tx_count': tx_count, 'tx_sum': tx_sum, 'avg_amount': avg})
    out_df = pd.DataFrame(rows)
    out_df.to_parquet(out_path, index=False)
    print('wrote node features to', out_path, 'count', len(out_df))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--edges', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    compute_aggregates(args.edges, args.out)
