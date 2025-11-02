"""
Chunked CSV -> edges parquet writer.

Usage:
python src/preprocess.py --input data/paysim.csv --out work/edges --id-db work/id_map.sqlite --chunk-size 100000
"""
import argparse
import os
import pandas as pd
from src.utils import IDMap

def process_paysim(input_csv, out_dir, id_db, chunk_size=100000):
    os.makedirs(out_dir, exist_ok=True)
    idmap = IDMap(id_db)
    reader = pd.read_csv(input_csv, chunksize=chunk_size)
    part = 0
    for chunk in reader:
        cols_lower = {c.lower(): c for c in chunk.columns}
        if 'nameOrig' not in chunk.columns and 'nameorig' in cols_lower:
            chunk['nameOrig'] = chunk[cols_lower['nameorig']]
        if 'nameDest' not in chunk.columns and 'namedest' in cols_lower:
            chunk['nameDest'] = chunk[cols_lower['namedest']]
        if 'amount' not in chunk.columns and 'amount' in cols_lower:
            chunk['amount'] = chunk[cols_lower['amount']]
        if 'step' not in chunk.columns and 'step' in cols_lower:
            chunk['step'] = chunk[cols_lower['step']]
        if 'type' not in chunk.columns and 'type' in cols_lower:
            chunk['type'] = chunk[cols_lower['type']]
        if 'isFraud' not in chunk.columns:
            if 'isfraud' in cols_lower:
                chunk['isFraud'] = chunk[cols_lower['isfraud']]
            else:
                chunk['isFraud'] = 0

        out_rows = []
        for idx, r in chunk.iterrows():
            src_raw = r.get('nameOrig')
            dst_raw = r.get('nameDest')
            if pd.isna(src_raw) or pd.isna(dst_raw):
                continue
            src = idmap.get_or_create(src_raw)
            dst = idmap.get_or_create(dst_raw)
            try:
                amt = float(r.get('amount', 0.0))
            except Exception:
                amt = 0.0
            out_rows.append({
                'src': int(src),
                'dst': int(dst),
                'amount': amt,
                'step': r.get('step', None),
                'type': r.get('type',''),
                'isFraud': int(r.get('isFraud', 0))
            })
        if not out_rows:
            continue
        df_out = pd.DataFrame(out_rows)
        out_path = os.path.join(out_dir, f'edges_part_{part:04d}.parquet')
        df_out.to_parquet(out_path, index=False)
        print('wrote', out_path, 'rows', len(df_out))
        part += 1
    idmap.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--id-db', default='id_map.sqlite')
    parser.add_argument('--chunk-size', type=int, default=100000)
    args = parser.parse_args()
    process_paysim(args.input, args.out, args.id_db, args.chunk_size)
