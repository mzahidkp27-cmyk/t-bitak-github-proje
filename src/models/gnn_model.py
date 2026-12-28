from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.models.features import (
    EDGE_FEAT_DIM,
    MAX_N,
    NODE_FEAT_DIM,
    extract_graph_tensors,
    warmup_feature_kernels,
)
from src.physics.config import PhysicsConfig, load_config

DATA_DIR = Path("outputs/datasets")
OUT_DIR = Path("outputs/models")


class MessagePassingLayer(nn.Module):
    """Edge-updating masked dense message passing layer with sum+max aggregation."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.edge_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        node_mask: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # h: (B, N, H), e: (B, N, N, H)
        n = h.shape[1]
        h_i = h.unsqueeze(2).expand(-1, -1, n, -1)  # source i
        h_j = h.unsqueeze(1).expand(-1, n, -1, -1)  # target j

        em = edge_mask.unsqueeze(-1)
        m_ij = self.msg_mlp(torch.cat([h_i, h_j, e], dim=-1)) * em

        # Aggregate incoming messages i -> j along dim=1
        agg_sum = m_ij.sum(dim=1)
        m_masked = m_ij.masked_fill(~em, -1.0e4)
        agg_max = m_masked.max(dim=1).values
        has_edge = edge_mask.any(dim=1, keepdim=False).unsqueeze(-1)
        agg_max = torch.where(has_edge, agg_max, torch.zeros_like(agg_max))

        # Node residual update
        h_upd = self.node_mlp(torch.cat([h, agg_sum, agg_max], dim=-1))
        h_new = self.node_norm(h + h_upd) * node_mask.unsqueeze(-1)

        # Edge residual update
        h_i_new = h_new.unsqueeze(2).expand(-1, -1, n, -1)
        h_j_new = h_new.unsqueeze(1).expand(-1, n, -1, -1)
        e_upd = self.edge_mlp(torch.cat([h_i_new, h_j_new, e], dim=-1))
        e_new = self.edge_norm(e + e_upd) * em

        return h_new, e_new


class MaglyGNN(nn.Module):
    """SO(2) rotation-invariant and node-permutation-invariant GNN for MAGLY risk prediction.

    Exact O(2) (rotation + mirror reflection) invariance can be enforced at inference via
    predict_gnn_probs(..., symmetrize_reflection=True).
    """

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        hidden_dim: int = 96,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.node_enc = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.edge_enc = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList([MessagePassingLayer(hidden_dim) for _ in range(n_layers)])
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 4, 128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        edge_feats: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, n, _ = node_feats.shape
        device = node_feats.device

        # Build active edge mask excluding self-loops
        eye = torch.eye(n, dtype=torch.bool, device=device).unsqueeze(0)
        edge_mask = node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & (~eye)

        # Readout indices strictly from invariant node features
        # Slot 2: is_candidate; Slots 4 & 5: log1p(f_ratio), log1p(|tau_ratio|)
        cand_weights = (node_feats[..., 2] > 0.5) & node_mask
        stress_score = torch.maximum(node_feats[..., 4], node_feats[..., 5])
        stress_score = stress_score.masked_fill(~node_mask, -1.0e9)
        stressed_idx = stress_score.argmax(dim=1)  # (B,)

        nm = node_mask.unsqueeze(-1)
        em = edge_mask.unsqueeze(-1)
        h = self.node_enc(node_feats) * nm
        e = self.edge_enc(edge_feats) * em

        for layer in self.layers:
            h, e = layer(h, e, node_mask, edge_mask)

        # Permutation-invariant & size-extrapolative readout
        h_masked = h.masked_fill(~nm, -1.0e4)
        h_max = h_masked.max(dim=1).values
        denom = node_mask.sum(dim=1, keepdim=True).clamp(min=1).to(h.dtype)
        h_mean = (h * nm).sum(dim=1) / denom

        # Candidate embedding (fallback to zero if none flagged)
        cw = cand_weights.to(h.dtype).unsqueeze(-1)
        h_cand = (h * cw).sum(dim=1) / cw.sum(dim=1).clamp(min=1.0)

        # Most-stressed node embedding
        batch_idx = torch.arange(b, device=device)
        h_stressed = h[batch_idx, stressed_idx]

        feat = torch.cat([h_max, h_mean, h_cand, h_stressed], dim=-1)
        logits = self.head(feat).squeeze(-1)
        return logits


def _eval_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    probs_list: List[np.ndarray] = []
    ys_list: List[np.ndarray] = []
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss = 0.0
    total_n = 0
    with torch.no_grad():
        for nf, ef, nm, y in loader:
            nf = nf.to(device, non_blocking=True)
            ef = ef.to(device, non_blocking=True)
            nm = nm.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(nf, ef, nm)
            total_loss += float(loss_fn(logits, y).item())
            total_n += int(y.shape[0])
            probs_list.append(torch.sigmoid(logits).cpu().numpy())
            ys_list.append(y.cpu().numpy())
    probs = np.concatenate(probs_list)
    ys = np.concatenate(ys_list).astype(np.uint8)
    return probs, ys, total_loss / max(total_n, 1)


def _metrics(y: np.ndarray, probs: np.ndarray, thresh: float) -> dict:
    preds = (probs >= thresh).astype(np.uint8)
    fp = int(np.sum((preds == 1) & (y == 0)))
    tn = int(np.sum((preds == 0) & (y == 0)))
    fn = int(np.sum((preds == 0) & (y == 1)))
    tp = int(np.sum((preds == 1) & (y == 1)))
    return {
        "acc": round(100.0 * float(accuracy_score(y, preds)), 2),
        "f1": round(100.0 * float(f1_score(y, preds, zero_division=0)), 2),
        "auc": round(100.0 * float(roc_auc_score(y, probs)), 2),
        "fpr": round(100.0 * fp / max(fp + tn, 1), 2),
        "fnr": round(100.0 * fn / max(fn + tp, 1), 2),
    }


def _tune_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.05, 0.95, 181):
        f1 = f1_score(y_true, (probs >= t).astype(np.uint8), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def load_or_build_graphs(cfg: PhysicsConfig) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    splits = ("train", "val", "test_id", "test_extrap")
    warmup_feature_kernels(cfg)
    out = {}
    t0 = time.perf_counter()
    for s in splits:
        d = np.load(DATA_DIR / f"{s}.npz")
        nf, ef, nm = extract_graph_tensors(d["pos"], d["theta"], d["radii"], d["n_stones"], cfg)
        y = d["exploded"].astype(np.float32)
        out[s] = (nf, ef, nm, y)
    print(f"Built SO(2)-invariant graph tensors for 40,000 samples in {time.perf_counter()-t0:.2f}s")
    return out


def _forward_probs_from_graphs(
    nf: np.ndarray,
    ef: np.ndarray,
    nm: np.ndarray,
    model: MaglyGNN,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    m = nf.shape[0]
    logits_out = np.zeros(m, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, m, batch_size):
            end = min(start + batch_size, m)
            t_nf = torch.from_numpy(nf[start:end]).to(device, non_blocking=True)
            t_ef = torch.from_numpy(ef[start:end]).to(device, non_blocking=True)
            t_nm = torch.from_numpy(nm[start:end]).to(device, non_blocking=True)
            logits_out[start:end] = model(t_nf, t_ef, t_nm).cpu().numpy()
    return logits_out


def predict_gnn_probs(
    pos: np.ndarray,
    theta: np.ndarray,
    radii: np.ndarray,
    n_stones: np.ndarray,
    model: MaglyGNN,
    cfg: PhysicsConfig,
    device: torch.device,
    batch_size: int = 512,
    symmetrize_reflection: bool = False,
) -> np.ndarray:
    """Fast batched inference returning explosion probabilities for arbitrary scenarios.

    When symmetrize_reflection=True, averages logits from the original and y-axis mirrored
    configurations to enforce exact O(2) (rotation + reflection) invariance.
    """
    model.eval()
    nf, ef, nm = extract_graph_tensors(pos, theta, radii, n_stones, cfg)
    logits = _forward_probs_from_graphs(nf, ef, nm, model, device, batch_size)

    if symmetrize_reflection:
        pos_m = np.array(pos, dtype=np.float32, copy=True)
        pos_m[..., 0] = -pos_m[..., 0]
        theta_m = np.array(theta, dtype=np.float32, copy=True)
        theta_m = np.mod(math.pi - theta_m, 2.0 * math.pi).astype(np.float32)
        nf_m, ef_m, nm_m = extract_graph_tensors(pos_m, theta_m, radii, n_stones, cfg)
        logits_m = _forward_probs_from_graphs(nf_m, ef_m, nm_m, model, device, batch_size)
        logits = 0.5 * (logits + logits_m)

    return (1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))).astype(np.float32)


def load_trained_gnn(
    checkpoint_path: Optional[Path] = None,
    device: Optional[torch.device] = None,
) -> Tuple[MaglyGNN, torch.device, float]:
    ckpt_path = checkpoint_path or (OUT_DIR / "gnn_best.pt")
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    model = MaglyGNN(
        node_dim=ckpt.get("node_dim", NODE_FEAT_DIM),
        edge_dim=ckpt.get("edge_dim", EDGE_FEAT_DIM),
        hidden_dim=ckpt.get("hidden_dim", 96),
        n_layers=ckpt.get("n_layers", 3),
    ).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, dev, float(ckpt.get("threshold", 0.5))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Training MaglyGNN on device: {device} ({dev_name})")

    cfg = load_config()
    graphs = load_or_build_graphs(cfg)

    def make_loader(split: str, batch_size: int, shuffle: bool) -> DataLoader:
        nf, ef, nm, y = graphs[split]
        ds = TensorDataset(
            torch.from_numpy(nf),
            torch.from_numpy(ef),
            torch.from_numpy(nm),
            torch.from_numpy(y),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, pin_memory=(device.type == "cuda"))

    train_loader = make_loader("train", batch_size=128, shuffle=True)
    val_loader = make_loader("val", batch_size=256, shuffle=False)
    id_loader = make_loader("test_id", batch_size=256, shuffle=False)
    ex_loader = make_loader("test_extrap", batch_size=256, shuffle=False)

    hidden_dim = 96
    n_layers = 3
    epochs = 35

    model = MaglyGNN(
        node_dim=NODE_FEAT_DIM, edge_dim=EDGE_FEAT_DIM, hidden_dim=hidden_dim, n_layers=n_layers
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"MaglyGNN trainable parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1.0e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc = -1.0
    best_state = None
    best_epoch = -1
    history: List[dict] = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        ep_t0 = time.perf_counter()

        for nf, ef, nm, y in train_loader:
            nf = nf.to(device, non_blocking=True)
            ef = ef.to(device, non_blocking=True)
            nm = nm.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(nf, ef, nm)
            loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            bs = int(y.shape[0])
            running_loss += float(loss.item()) * bs
            seen += bs

        scheduler.step()
        train_loss = running_loss / max(seen, 1)
        val_probs, val_y, val_loss = _eval_split(model, val_loader, device)
        val_auc = float(roc_auc_score(val_y, val_probs))
        val_acc = float(accuracy_score(val_y, (val_probs >= 0.5).astype(np.uint8)))
        val_f1 = float(f1_score(val_y, (val_probs >= 0.5).astype(np.uint8)))
        ep_s = time.perf_counter() - ep_t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(100.0 * val_acc, 2),
                "val_f1": round(100.0 * val_f1, 2),
                "val_auc": round(100.0 * val_auc, 2),
                "lr": round(optimizer.param_groups[0]["lr"], 6),
                "time_s": round(ep_s, 2),
            }
        )

        marker = ""
        if val_auc > best_auc:
            best_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            marker = " *BEST*"

        if epoch == 1 or epoch % 5 == 0 or marker:
            print(
                f"Epoch {epoch:2d}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_acc={val_acc*100:5.2f}% | val_auc={val_auc*100:5.2f}% | {ep_s:.2f}s{marker}"
            )

    train_time_s = time.perf_counter() - t_start
    assert best_state is not None
    model.load_state_dict(best_state)

    p_val, y_val, _ = _eval_split(model, val_loader, device)
    thresh = _tune_f1_threshold(y_val, p_val)
    p_id, y_id, _ = _eval_split(model, id_loader, device)
    p_ex, y_ex, _ = _eval_split(model, ex_loader, device)

    m_val = _metrics(y_val, p_val, thresh)
    m_id = _metrics(y_id, p_id, thresh)
    m_ex = _metrics(y_ex, p_ex, thresh)

    torch.save(
        {
            "state_dict": best_state,
            "node_dim": NODE_FEAT_DIM,
            "edge_dim": EDGE_FEAT_DIM,
            "hidden_dim": hidden_dim,
            "n_layers": n_layers,
            "threshold": thresh,
            "best_epoch": best_epoch,
            "best_val_auc": round(100.0 * best_auc, 2),
            "n_params": n_params,
        },
        OUT_DIR / "gnn_best.pt",
    )

    np.savez_compressed(
        OUT_DIR / "gnn_preds.npz",
        val=p_val.astype(np.float32),
        test_id=p_id.astype(np.float32),
        test_extrap=p_ex.astype(np.float32),
    )

    gnn_summary = {
        "device": dev_name,
        "n_params": n_params,
        "hidden_dim": hidden_dim,
        "n_layers": n_layers,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "train_time_s": round(train_time_s, 2),
        "threshold": round(thresh, 3),
        "val": m_val,
        "test_id": m_id,
        "test_extrap": m_ex,
        "history": history,
    }
    with open(OUT_DIR / "gnn_results.json", "w", encoding="utf-8") as f:
        json.dump(gnn_summary, f, indent=2, ensure_ascii=False)

    print(f"\n=== MaglyGNN Best Checkpoint (Epoch {best_epoch}, {train_time_s:.1f}s total) ===")
    print(f"  val         : Acc={m_val['acc']:.2f}% | F1={m_val['f1']:.2f}% | AUC={m_val['auc']:.2f}% | FPR={m_val['fpr']:.2f}%")
    print(f"  test_id     : Acc={m_id['acc']:.2f}% | F1={m_id['f1']:.2f}% | AUC={m_id['auc']:.2f}% | FPR={m_id['fpr']:.2f}%")
    print(f"  test_extrap : Acc={m_ex['acc']:.2f}% | F1={m_ex['f1']:.2f}% | AUC={m_ex['auc']:.2f}% | FPR={m_ex['fpr']:.2f}%")


if __name__ == "__main__":
    main()
