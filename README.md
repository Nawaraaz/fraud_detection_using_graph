# Fraud Graph System - Demo (out-of-core, explainable)

This project provides a runnable demo pipeline for graph-based fraud & anomaly detection
that is RAM-aware, out-of-core friendly, and provides explainability outputs.

Folders:
- `src/` : core pipeline scripts (preprocess, neighbor index, embeddings, explain)
- `services/ui/` : Streamlit UI to demo and explain top suspicious nodes
- `run_pipeline.py` : orchestrator that probes system RAM and runs the pipeline stages
- `work/` : default working directory created at runtime containing edges, nodes, neighbors, models

Quick start (small demo):
1. Create virtualenv and install:
