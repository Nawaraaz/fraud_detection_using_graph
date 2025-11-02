"""
Optional GraphSAGE training (requires torch + torch_geometric).
This is a skeleton showing how to train with NeighborLoader; for production on huge graphs use on-disk neighbor store + custom sampler.
"""
import argparse
import os
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
import pandas as pd

class GraphSAGEModel(torch.nn.Module):
    def __init__(self, in_channels, hidden, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.lin = torch.nn.Linear(hidden, out_channels)
    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        return self.lin(x)

def load_data_from_parquets(edges_dir, nodes_parquet):
    import glob
    files = sorted(glob.glob(os.path.join(edges_dir,'*.parquet')))
    edge_list = []
    for f in files:
        df = pd.read_parquet(f)
        edge_list.append(df[['src','dst']])
    edges = pd.concat(edge_list)
    edge_index = torch.tensor(edges.values.T, dtype=torch.long)
    nodes = pd.read_parquet(nodes_parquet).set_index('node').sort_index()
    x = torch.tensor(nodes[['tx_count','tx_sum','avg_amount']].fillna(0.0).values, dtype=torch.float)
    if 'label' in nodes.columns or 'isFraud' in nodes.columns:
        y = torch.tensor((nodes['label'].fillna(0).astype(int).values if 'label' in nodes.columns else nodes['isFraud'].fillna(0).astype(int).values), dtype=torch.long)
    else:
        y = torch.zeros(x.shape[0], dtype=torch.long)
    data = Data(x=x, edge_index=edge_index, y=y)
    return data

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--edges', required=True)
    parser.add_argument('--nodes', required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--out', default='models/graphsage.pt')
    args = parser.parse_args()
    data = load_data_from_parquets(args.edges, args.nodes)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = GraphSAGEModel(data.num_node_features, 128, 2).to(device)
    data = data.to(device)
    loader = NeighborLoader(data, num_neighbors=[25,10], batch_size=512, input_nodes=None)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index)
            loss = F.cross_entropy(out, batch.y)
            loss.backward()
            opt.step(); opt.zero_grad()
            total_loss += loss.item()
        print('epoch', epoch, 'loss', total_loss)
    torch.save(model.state_dict(), args.out)
    print('saved', args.out)
