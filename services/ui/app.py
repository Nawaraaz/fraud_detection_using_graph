"""
Streamlit UI for demo. Upload cleaned PaySim or Credit Card CSV and run interactive demo:
- Builds small in-memory graph (demo) or loads precomputed models from work/models
- Computes Node2Vec, IsolationForest, shows top suspicious nodes
- Visualizes ego graphs using PyVis and shows basic textual reasons
"""
import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
from node2vec import Node2Vec
from pyvis.network import Network
import os
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

st.set_page_config(layout='wide')
st.title("Fraud Graph System — Demo UI")

uploaded = st.file_uploader("Upload cleaned CSV (PaySim or CreditCard)", type=['csv'])
use_sample = st.checkbox("Use local sample (if available)")

if uploaded is None and not use_sample:
    st.info("Upload a cleaned PaySim or Credit Card CSV, or check sample option.")

df = None
if use_sample:
    sample_path = os.path.join(os.path.dirname(__file__), 'data', 'paysim_sample.csv')
    if os.path.exists(sample_path):
        df = pd.read_csv(sample_path)
    else:
        st.error("No sample found at services/ui/data/paysim_sample.csv. Upload CSV.")
if uploaded:
    df = pd.read_csv(uploaded)

if df is not None:
    cols = set([c.lower() for c in df.columns])
    is_paysim = {'step','type','amount','nameorig','namedest'}.issubset(cols)
    is_cc = any(c.lower().startswith('v') for c in df.columns)

    if is_paysim:
        st.success("Detected PaySim format.")
        max_rows = st.slider("Rows to use in demo graph", min_value=1000, max_value=min(100000, len(df)), value=5000, step=1000)
        dfn = df.head(max_rows)
        G = nx.DiGraph()
        for _, r in dfn.iterrows():
            s = str(r.get('nameOrig'))
            d = str(r.get('nameDest'))
            if s == '' or d == '':
                continue
            G.add_node(s)
            G.add_node(d)
            G.add_edge(s, d, amount=float(r.get('amount', 0.0)), isFraud=int(r.get('isFraud', 0) if 'isFraud' in r else 0))
        st.write("Graph nodes:", G.number_of_nodes(), "edges:", G.number_of_edges())
        with st.spinner("Computing Node2Vec"):
            n2v = Node2Vec(G, dimensions=32, walk_length=10, num_walks=50, workers=2, quiet=True)
            model = n2v.fit(window=5, min_count=1)
            nodes = list(G.nodes())
            emb = np.vstack([model.wv[str(n)] for n in nodes])
        scaler = StandardScaler()
        Xs = scaler.fit_transform(emb)
        iso = IsolationForest(n_estimators=200, contamination=0.01)
        iso.fit(Xs)
        scores = iso.score_samples(Xs)
        df_nodes = pd.DataFrame({'node': nodes, 'score': scores})
        df_nodes = df_nodes.sort_values('score')
        st.subheader("Top suspicious nodes (lowest score)")
        st.dataframe(df_nodes.head(20))

        sel = st.text_input("Node id to visualize ego-graph (copy from table above)")
        if sel and sel in G.nodes():
            ego = nx.ego_graph(G, sel, radius=2)
            net = Network(height='600px', width='100%')
            for n in ego.nodes():
                net.add_node(n, label=str(n))
            for u,v in ego.edges():
                net.add_edge(u, v)
            net.repulsion(node_distance=120)
            path = 'tmp_vis.html'
            net.save_graph(path)
            html = open(path, 'r', encoding='utf-8').read()
            st.components.v1.html(html, height=600, scrolling=True)
        elif sel:
            st.warning("Node not present in demo graph.")
    elif is_cc:
        st.success("Detected Credit Card format.")
        st.info("k-NN graph over V1..V28 features is constructed for demo.")
        vcols = [c for c in df.columns if c.lower().startswith('v')]
        feats = df[vcols + ['Amount']].fillna(0.0)
        pca = PCA(n_components=min(10, feats.shape[1]))
        Xr = pca.fit_transform(feats.values)
        k = st.slider("k for k-NN", 1, 20, 5)
        nbrs = NearestNeighbors(n_neighbors=k+1).fit(Xr)
        dists, inds = nbrs.kneighbors(Xr)
        G = nx.Graph()
        for i in range(len(df)):
            G.add_node(i, label=int(df.loc[i,'Class']))
        for i, neigh in enumerate(inds):
            for j in neigh[1:]:
                if not G.has_edge(i,j):
                    G.add_edge(i,j)
        st.write("nodes:", G.number_of_nodes(), "edges:", G.number_of_edges())
        n2v = Node2Vec(G, dimensions=32, walk_length=10, num_walks=50, workers=2, quiet=True)
        model = n2v.fit(window=5, min_count=1)
        nodes = list(G.nodes())
        emb = np.vstack([model.wv[str(n)] for n in nodes])
        scaler = StandardScaler(); Xs = scaler.fit_transform(emb)
        iso = IsolationForest(n_estimators=200, contamination=0.01)
        iso.fit(Xs)
        scores = iso.score_samples(Xs)
        df_nodes = pd.DataFrame({'node': nodes, 'score': scores, 'label': [int(df.loc[n,'Class']) for n in nodes]})
        df_nodes = df_nodes.sort_values('score')
        st.subheader("Top suspicious transactions")
        st.dataframe(df_nodes.head(20))
        sel = st.number_input("Select node index to visualize", min_value=0, max_value=len(df)-1, value=0)
        if st.button("Show ego graph"):
            ego = nx.ego_graph(G, sel, radius=2)
            net = Network(height='600px', width='100%')
            for n in ego.nodes():
                lab = str(n) + (' (fraud)' if df.loc[n,'Class']==1 else '')
                net.add_node(n, label=lab)
            for u,v in ego.edges():
                net.add_edge(u, v)
            net.save_graph('tmp_vis.html')
            html = open('tmp_vis.html','r', encoding='utf-8').read()
            st.components.v1.html(html, height=600, scrolling=True)
    else:
        st.error("Unrecognized dataset format. Provide cleaned PaySim or CreditCard CSV.")
