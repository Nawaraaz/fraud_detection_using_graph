"""
Explainability helpers:
- shap_explain: TreeExplainer for RF/XGBoost
- gnn_explain: GNNExplainer for PyG models (if available)
"""
import joblib
import os

try:
    import shap
except Exception:
    shap = None

try:
    import torch
    from torch_geometric.nn import GNNExplainer
    has_pyg = True
except Exception:
    has_pyg = False

def shap_explain(rf_model_path, X_instance, feature_names):
    if shap is None:
        return {'error':'shap not installed'}
    rf = joblib.load(rf_model_path)
    expl = shap.TreeExplainer(rf)
    vals = expl.shap_values(X_instance)
    abs_vals = abs(vals[1]) if isinstance(vals, list) else abs(vals)
    idx = abs_vals.argsort()[::-1][:10]
    out = [{'feature': feature_names[i], 'shap': float(abs_vals[i])} for i in idx]
    return out

def gnn_explain(model, node_idx, data, epochs=200):
    if not has_pyg:
        return {'error':'torch_geometric not installed'}
    explainer = GNNExplainer(model, epochs=epochs)
    node_feat_mask, edge_mask = explainer.explain_node(node_idx, data.x, data.edge_index)
    return {'node_feat_mask': node_feat_mask.tolist(), 'edge_mask': edge_mask.tolist()}
