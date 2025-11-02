#!/usr/bin/env python3
"""
Orchestrator script to run the pipeline automatically:
- probes available RAM and suggests chunk_size
- runs: preprocess -> node aggregates -> neighbor index -> embed_and_score -> (optional) GraphSAGE
- writes .done markers in workdir to resume
"""
import argparse, os, subprocess, sys, json, time
from pathlib import Path

def run_cmd(cmd):
    print("RUN:", " ".join(cmd))
    r = subprocess.run(cmd, shell=False)
    if r.returncode != 0:
        raise SystemExit(f"Command failed: {' '.join(cmd)}")

def ensure_done_marker(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({'done': True, 'ts': time.time()}))

def check_done(path):
    return Path(path).exists()

def main(args):
    # probe system for chunk size
    sys_probe_path = os.path.join('src', 'sys_probe.py')
    if not os.path.exists(sys_probe_path):
        raise SystemExit("Missing src/sys_probe.py")
    import runpy
    res = runpy.run_path(sys_probe_path)
    available = res['get_system_memory_bytes']()
    chunk_rows = res['compute_chunk_rows'](available, target_fraction=args.mem_frac, paysim=(args.type=='paysim'))
    print(f"Auto-selected chunk rows: {chunk_rows}")

    workdir = Path(args.workdir)
    edges_dir = workdir / 'edges'
    nodes_dir = workdir / 'nodes'
    neigh_dir = workdir / 'neighbors'
    models_dir = workdir / 'models'
    explanations_dir = workdir / 'explanations'
    for d in [edges_dir, nodes_dir, neigh_dir, models_dir, explanations_dir]:
        d.mkdir(parents=True, exist_ok=True)

    preprocess_done = workdir / 'preprocess.done'
    if not preprocess_done.exists():
        print("Starting preprocess ...")
        cmd = [sys.executable, 'src/preprocess.py', '--input', args.input, '--out', str(edges_dir), '--id-db', str(workdir/'id_map.sqlite'), '--chunk-size', str(chunk_rows)]
        run_cmd(cmd)
        ensure_done_marker(preprocess_done)
    else:
        print("Preprocess already done, skipping.")

    node_agg_done = workdir / 'node_aggregates.done'
    if not node_agg_done.exists():
        print("Node aggregates ...")
        cmd = [sys.executable, 'src/node_aggregates.py', '--edges', str(edges_dir), '--out', str(nodes_dir/'node_features.parquet')]
        run_cmd(cmd)
        ensure_done_marker(node_agg_done)
    else:
        print("Node aggregates done, skipping.")

    neighbor_done = workdir / 'neighbor_index.done'
    if not neighbor_done.exists():
        print("Neighbor index ...")
        cmd = [sys.executable, 'src/neighbor_index.py', '--edges', str(edges_dir), '--out', str(neigh_dir)]
        run_cmd(cmd)
        ensure_done_marker(neighbor_done)
    else:
        print("Neighbor index exists, skipping.")

    embed_done = workdir / 'embeddings.done'
    if not embed_done.exists():
        print("Embeddings + detectors ...")
        cmd = [sys.executable, 'src/embed_and_score.py', '--edges', str(edges_dir), '--out', str(models_dir), '--nodes', str(nodes_dir/'node_features.parquet'), '--max-parts', str(args.max_parts)]
        run_cmd(cmd)
        ensure_done_marker(embed_done)
    else:
        print("Embeddings already generated, skipping.")

    if args.train_graphsage:
        gs_done = workdir / 'graphsage.done'
        if not gs_done.exists():
            print("Training GraphSAGE ...")
            cmd = [sys.executable, 'src/train_graphsage.py', '--edges', str(edges_dir), '--nodes', str(nodes_dir/'node_features.parquet'), '--epochs', str(args.epochs), '--out', str(models_dir/'graphsage.pt')]
            run_cmd(cmd)
            ensure_done_marker(gs_done)
        else:
            print("GraphSAGE already trained, skipping.")

    print("Pipeline complete, artifacts under:", workdir)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--type', choices=['paysim','creditcard'], required=True)
    p.add_argument('--workdir', default='./work')
    p.add_argument('--mem-frac', type=float, default=0.25, help='fraction of available RAM to use for a chunk')
    p.add_argument('--max-parts', type=int, default=20, help='how many edge parts Node2Vec should read (0=all)')
    p.add_argument('--train-graphsage', action='store_true')
    p.add_argument('--epochs', type=int, default=10)
    args = p.parse_args()
    main(args)
