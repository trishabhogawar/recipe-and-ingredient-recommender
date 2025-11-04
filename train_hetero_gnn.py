#!/usr/bin/env python3
# train_hetero_gnn.py — chemistry-upweighted, robust across torch/PyG versions

from pathlib import Path
from contextlib import nullcontext
import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv
from torch_geometric.utils import negative_sampling
from torch_geometric.data.storage import BaseStorage

GRAPH_PT = Path("data/graph/hetero_graph.pt")
EMB_OUT  = Path("data/graph/ingredient_embeddings.pt")

# -------------------------
# Safe loader across torch versions
# -------------------------
def safe_load_hetero(path: Path) -> HeteroData:
    cm = nullcontext()
    try:
        add_fn = getattr(torch.serialization, "add_safe_globals", None)
        if add_fn is not None:
            maybe_cm = add_fn([BaseStorage])
            if maybe_cm is not None:
                cm = maybe_cm
    except Exception:
        cm = nullcontext()
    with cm:
        return torch.load(path, weights_only=False)

# -------------------------
# Model
# -------------------------
class HeteroSAGE(torch.nn.Module):
    def __init__(self, meta, in_dims, hid=256, out=128):
        super().__init__()
        # meta: list[(src, rel, dst)]
        self.conv1 = HeteroConv(
            {et: SAGEConv((in_dims[et[0]], in_dims[et[2]]), hid) for et in meta},
            aggr="sum",
        )
        self.conv2 = HeteroConv(
            {et: SAGEConv((hid, hid), out) for et in meta},
            aggr="sum",
        )

    def forward(self, x_dict, edge_index_dict):
        h = self.conv1(x_dict, edge_index_dict)
        h = {k: v.relu() for k, v in h.items()}
        h = self.conv2(h, edge_index_dict)
        # L2-normalize for cosine neighbors
        return {k: F.normalize(v, p=2, dim=-1) for k, v in h.items()}

# -------------------------
# Loss
# -------------------------
def bce_edge_loss(
    z_src: torch.Tensor,
    z_dst: torch.Tensor,
    pos_edge_index: torch.Tensor,
    num_nodes_src: int,
    num_nodes_dst: int,
    num_negs: int | None = None,
    temperature: float = 0.07,
):
    s, t = pos_edge_index
    if s.numel() == 0:
        return torch.tensor(0.0, dtype=z_src.dtype, device=z_src.device)

    pos = (z_src[s] * z_dst[t]).sum(-1) / temperature
    num_negs = num_negs or pos.shape[0]
    neg = negative_sampling(
        edge_index=pos_edge_index,
        num_nodes=(num_nodes_src, num_nodes_dst),
        num_neg_samples=num_negs,
        method="dense",
    )
    ns, nt = neg
    neg_logits = (z_src[ns] * z_dst[nt]).sum(-1) / temperature

    logits = torch.cat([pos, neg_logits], dim=0)
    labels = torch.cat([torch.ones_like(pos), torch.zeros_like(neg_logits)], dim=0)
    return F.binary_cross_entropy_with_logits(logits, labels)

# -------------------------
# Train
# -------------------------
def main():
    data: HeteroData = safe_load_hetero(GRAPH_PT)

    # Build clean dictionaries
    node_types = [nt for nt in data.node_types if hasattr(data[nt], "x")]
    in_dims = {nt: data[nt].x.size(-1) for nt in node_types}

    edge_types = [et for et in data.edge_types if isinstance(et, tuple) and len(et) == 3]
    clean_edge_index_dict = {}
    for et in edge_types:
        store = data[et]
        if hasattr(store, "edge_index") and store.edge_index is not None and store.edge_index.numel() > 0:
            clean_edge_index_dict[et] = store.edge_index

    if not clean_edge_index_dict:
        raise RuntimeError("No valid edge_index relations found. Recheck prep_flavorgraph.py outputs.")

    print("Node types:", node_types)
    print("Edge types:", list(clean_edge_index_dict.keys()))

    # Chemistry-upweighted loss
    rel_weights = {
        ("ingredient","flavor","ingredient"): 5.0,   # ↑ emphasize chemistry
        ("ingredient","cooccur","ingredient"): 0.5,  # ↓ downweight co-occur
        ("ingredient","has","compound"): 1.0,
        ("compound","in","ingredient"): 1.0,
    }

    device = torch.device("cpu")
    meta = list(clean_edge_index_dict.keys())
    model = HeteroSAGE(meta, in_dims, hid=256, out=128).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    max_epochs = 200  # a bit longer to learn stronger chemistry
    for epoch in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad()

        z = model({nt: data[nt].x for nt in node_types}, clean_edge_index_dict)

        loss = 0.0
        for rel, ei in clean_edge_index_dict.items():
            src, _, dst = rel
            zsrc = z[src]; zdst = z[dst]
            l = bce_edge_loss(zsrc, zdst, ei, zsrc.size(0), zdst.size(0))
            loss = loss + rel_weights.get(rel, 1.0) * l

        loss.backward()
        opt.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | loss {loss.item():.4f}")

    # Save ingredient embeddings
    model.eval()
    with torch.no_grad():
        z = model({nt: data[nt].x for nt in node_types}, clean_edge_index_dict)

    if "ingredient" not in z:
        raise RuntimeError("No 'ingredient' node type in embeddings. Check prep script node names.")

    EMB_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"emb": z["ingredient"].cpu()}, EMB_OUT)
    print(f"Saved ingredient embeddings → {EMB_OUT}")

if __name__ == "__main__":
    main()
