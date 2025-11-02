"""
Create Node2Vec embeddings (or fallback) and train detectors:
- IsolationForest on embeddings
- RandomForest (if node labels present in node features)

Outputs saved under --out directory:
- embeddings.parquet
- isolation_forest.joblib
- scaler.joblib
- rf_model.joblib (if trained)
"""
import argparse
import os
import pandas as pd
import numpy as np
import networkx as nx
from node2vec import Node2Vec
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

def build_graph_from_edges(edges_dir, max_parts=None):
    files = sorted([os.path.join(edges_dir,f) for f in os.listdir(edges_dir) if f.endswith('.parquet')])
    G = nx.Graph()
    for i,f in enumerate(files):
        if max_parts and i>=max_parts:
            break
        df = pd.read_parquet(f)
        for _,r in df.iterrows():
            s=int(r['src']); d=int(r['dst'])
            if not G.has_node(s): G.add_node(s)
            if not G.has_node(d): G.add_node(d)
            G.add_edge(s,d, amount=float(r.get('amount',0.0)))
    return G

def compute_node2vec_embeddings(G, dimensions=64, walk_length=30, num_walks=100, workers=2):
    node2vec = Node2Vec(G, dimensions=dimensions, walk_length=walk_length, num_walks=num_walks, workers=workers, quiet=True)
    model = node2vec.fit(window=10, min_count=1)
    nodes = list(G.nodes())
    emb = np.vstack([model.wv[str(n)] for n in nodes])
    emb_df = pd.DataFrame(emb, index=nodes)
    emb_df.index.name = 'node'
    return emb_df, model

def train_detectors(emb_df, nodes_feat_parquet=None, out_dir='models'):
    os.makedirs(out_dir, exist_ok=True)
    X = emb_df.values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
    iso.fit(Xs)
    joblib.dump(iso, os.path.join(out_dir, 'isolation_forest.joblib'))
    joblib.dump(scaler, os.path.join(out_dir, 'scaler.joblib'))
    if nodes_feat_parquet and os.path.exists(nodes_feat_parquet):
        nf = pd.read_parquet(nodes_feat_parquet)
        if 'label' in nf.columns or 'isFraud' in nf.columns:
            label_col = 'label' if 'label' in nf.columns else 'isFraud'
            nf2 = nf.set_index('node')
            # align index order
            emb_index = emb_df.index.astype(int).tolist()
            y = nf2.loc[emb_index][label_col].fillna(0).astype(int).values
            rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42)
            rf.fit(Xs, y)
            joblib.dump(rf, os.path.join(out_dir, 'rf_model.joblib'))
    print('saved models to', out_dir)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--edges', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--nodes', required=False)
    parser.add_argument('--max-parts', type=int, default=10)
    args = parser.parse_args()
    G = build_graph_from_edges(args.edges, max_parts=args.max_parts if args.max_parts>0 else None)
    print('graph nodes', G.number_of_nodes(), 'edges', G.number_of_edges())
    emb_df, _ = compute_node2vec_embeddings(G, dimensions=64, walk_length=20, num_walks=80, workers=4)
    os.makedirs(args.out, exist_ok=True)
    emb_df.to_parquet(os.path.join(args.out, 'embeddings.parquet'))
    train_detectors(emb_df, nodes_feat_parquet=args.nodes, out_dir=args.out)
