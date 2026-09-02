"""BCE 训练、早停、validation 选阈值、test 评估。

B6 在训练开始时加载对应 horizon 的 B1 权重；当 B1 checkpoint 缺失时自动补跑一次 B1。
"""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .evaluation import best_threshold, binary_metrics, sigmoid
from .models import build_model


def resolve_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _b6_trace(samples, model_name):
    return samples.tpd_traces[model_name]


def make_loader(samples, model, batch_size, shuffle):
    if model.name.startswith("b6_"):
        arrays = (samples.imu, _b6_trace(samples, model.name), samples.y)
    elif model.name == "b1_imu":
        arrays = (samples.imu, samples.y)
    elif model.name == "b2_tpd":
        arrays = (samples.tpd, samples.y)
    else:
        arrays = (samples.imu, samples.tpd, samples.y)
    tensors = [torch.from_numpy(x) for x in arrays]
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)


def _unpack_batch(batch, model):
    device = next(model.parameters()).device
    if model.name.startswith("b6_"):
        imu, tpd_trace, y = batch
        return imu.to(device), tpd_trace.to(device), y.to(device)
    if model.name == "b1_imu":
        imu, y = batch
        return imu.to(device), None, y.to(device)
    if model.name == "b2_tpd":
        tpd, y = batch
        return None, tpd.to(device), y.to(device)
    imu, tpd, y = batch
    return imu.to(device), tpd.to(device), y.to(device)


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total = 0.0
    for batch in loader:
        imu, tpd_or_trace, y = _unpack_batch(batch, model)
        with torch.set_grad_enabled(train):
            loss = criterion(model(imu, tpd_or_trace), y)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        total += loss.item() * len(y)
    return total / len(loader.dataset)


def predict(model, samples, batch_size, device):
    loader = make_loader(samples, model, batch_size, False)
    logits = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            imu, tpd_or_trace, _ = _unpack_batch(batch, model)
            logits.append(model(imu, tpd_or_trace).cpu().numpy())
    return sigmoid(np.concatenate(logits))


def train_model(model, train, val, cfg, device):
    train_loader = make_loader(train, model, cfg.batch_size, True)
    val_loader = make_loader(val, model, cfg.batch_size, False)
    positives = float(train.y.sum())
    pos_weight = torch.tensor((len(train) - positives) / positives, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_loss, best_state, stale = float("inf"), None, 0
    for epoch in range(1, cfg.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss = run_epoch(model, val_loader, criterion, device)
        if val_loss < best_loss - 1e-6:
            best_loss, stale = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0 or stale >= cfg.patience:
            print(f"    epoch {epoch:3d} train={train_loss:.4f} val={val_loss:.4f}")
        if stale >= cfg.patience:
            break
    model.load_state_dict(best_state)
    return model


def latency_p95(model, sample, device, iterations=100):
    if model.name.startswith("b6_"):
        imu = torch.from_numpy(sample.imu[:1]).to(device)
        trace = torch.from_numpy(_b6_trace(sample, model.name)[:1]).to(device)
    elif model.name == "b1_imu":
        imu = torch.from_numpy(sample.imu[:1]).to(device); trace = None
    elif model.name == "b2_tpd":
        imu = None; trace = torch.from_numpy(sample.tpd[:1]).to(device)
    else:
        imu = torch.from_numpy(sample.imu[:1]).to(device)
        trace = torch.from_numpy(sample.tpd[:1]).to(device)
    times = []
    model.eval()
    def sync():
        if device.type == "cuda": torch.cuda.synchronize()
        if device.type == "mps": torch.mps.synchronize()
    with torch.no_grad():
        for _ in range(10):
            model(imu, trace)
        sync()
        for _ in range(iterations):
            sync(); start = time.perf_counter_ns(); model(imu, trace); sync()
            times.append((time.perf_counter_ns() - start) / 1e6)
    return float(np.percentile(times, 95))


def _b1_checkpoint_path(output_dir, horizon):
    return Path(output_dir) / "checkpoints" / f"b1_imu_h{horizon}.pt"


def _load_b1_into_b6(b6_model, checkpoint):
    state = checkpoint["model"]
    own = b6_model.state_dict()
    b6_state = {
        k: v for k, v in state.items()
        if k.startswith("imu_encoder.") and k in own
    }
    # imu_head 在 B1 中属于 model.head；将其映射为 imu_head.*。
    head_keys = [k for k in state if k.startswith("head.")]
    for k in head_keys:
        target = "imu_head." + k[len("head."):]
        if target in own:
            b6_state[target] = state[k]
    missing = [k for k in own if k.startswith(("imu_encoder.", "imu_head.")) and k not in b6_state]
    if missing:
        raise RuntimeError(f"B1 checkpoint 缺少 B6 期望的权重: {missing[:4]}...")
    b6_model.load_state_dict(b6_state, strict=False)


def _train_b1_first(horizon, data, cfg, device, output_dir):
    print(f"    缺少 B1 checkpoint；先补跑 b1_imu h={horizon}")
    b1_cfg = cfg.models.b1_imu
    b1_model = build_model("b1_imu", cfg).to(device)
    b1_model = train_model(b1_model, data["train"], data["val"], b1_cfg, device)
    val_p = predict(b1_model, data["val"], b1_cfg.batch_size, device)
    threshold = best_threshold(data["val"].y, val_p)
    ckpt_path = _b1_checkpoint_path(output_dir, horizon)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in b1_model.state_dict().items()}
    torch.save({"model_name": "b1_imu", "horizon": horizon, "model": state, "threshold": threshold}, ckpt_path)
    return {"model": state, "horizon": horizon, "threshold": threshold}


def run_experiment(name, horizon, data, cfg):
    train_cfg = getattr(cfg.models, name)
    device = resolve_device(cfg.train.device)
    output_dir = Path(cfg.output_dir)
    b1_ckpt = None
    if name.startswith("b6_"):
        ckpt_path = _b1_checkpoint_path(output_dir, horizon)
        if ckpt_path.is_file():
            b1_ckpt = torch.load(ckpt_path, map_location="cpu")
        else:
            b1_ckpt = _train_b1_first(horizon, data, cfg, device, output_dir)
    model = build_model(name, cfg).to(device)
    if b1_ckpt is not None:
        _load_b1_into_b6(model, b1_ckpt)
    model = train_model(model, data["train"], data["val"], train_cfg, device)
    val_p = predict(model, data["val"], train_cfg.batch_size, device)
    threshold = best_threshold(data["val"].y, val_p)
    test_p = predict(model, data["test"], train_cfg.batch_size, device)
    row = {
        "model": name, "horizon": horizon,
        **binary_metrics(data["test"].y, test_p, threshold),
        "latency_p95_ms": latency_p95(model, data["test"], device),
    }
    path = output_dir / "checkpoints" / f"{name}_h{horizon}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    extra = {}
    if name.startswith("b6_"):
        extra = {
            "b1_source": f"b1_imu_h{horizon}.pt",
            "trace_scales": data["train"].trace_scales.get(name),
            "left_cols": getattr(train_cfg, "left_cols", None),
            "col_start": getattr(train_cfg, "col_start", 0),
            "tau_ms": getattr(train_cfg, "trace_tau_ms", None),
        }
    torch.save({"model_name": name, "horizon": horizon, "model": state,
                "threshold": threshold, **extra}, path)
    return row, test_p
