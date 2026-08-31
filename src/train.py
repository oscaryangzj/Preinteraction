"""BCE 训练、早停、validation 选阈值、test 评估。"""
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .evaluation import best_threshold, binary_metrics, sigmoid
from .models import TIME_SURFACE_NAME, build_model


def resolve_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _tpd_input(samples, model):
    if model.name != TIME_SURFACE_NAME:
        return samples.tpd
    if samples.time_surface is None:
        raise ValueError("time-surface 模型缺少 samples.time_surface")
    return np.concatenate((samples.time_surface, samples.tpd[:, -1]), axis=1)


def make_loader(samples, model, batch_size, shuffle):
    if model.name == "b1_imu":
        arrays = (samples.imu, samples.y)
    elif model.name == "b2_tpd":
        arrays = (samples.tpd, samples.y)
    else:
        arrays = (samples.imu, _tpd_input(samples, model), samples.y)
    tensors = [torch.from_numpy(x) for x in arrays]
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total = 0.0
    for batch in loader:
        if model.name == "b1_imu":
            imu, y = batch; imu, tpd = imu.to(device), None
        elif model.name == "b2_tpd":
            tpd, y = batch; imu, tpd = None, tpd.to(device)
        else:
            imu, tpd, y = batch; imu, tpd = imu.to(device), tpd.to(device)
        y = y.to(device)
        with torch.set_grad_enabled(train):
            loss = criterion(model(imu, tpd), y)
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
            if model.name == "b1_imu":
                imu, _ = batch; logits.append(model(imu.to(device), None).cpu().numpy())
            elif model.name == "b2_tpd":
                tpd, _ = batch; logits.append(model(None, tpd.to(device)).cpu().numpy())
            else:
                imu, tpd, _ = batch
                logits.append(model(imu.to(device), tpd.to(device)).cpu().numpy())
    return sigmoid(np.concatenate(logits))


def train_model(model, train, val, cfg, device):
    train_loader = make_loader(train, model, cfg.batch_size, True)
    val_loader = make_loader(val, model, cfg.batch_size, False)
    positives = float(train.y.sum())
    pos_weight = torch.tensor((len(train) - positives) / positives, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg.lr, weight_decay=cfg.weight_decay)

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
    imu = torch.from_numpy(sample.imu[:1]).to(device) if model.name != "b2_tpd" else None
    tpd = (
        torch.from_numpy(_tpd_input(sample, model)[:1]).to(device)
        if model.name != "b1_imu" else None
    )
    times = []
    model.eval()
    def sync():
        if device.type == "cuda": torch.cuda.synchronize()
        if device.type == "mps": torch.mps.synchronize()
    with torch.no_grad():
        for _ in range(10):
            model(imu, tpd)
        sync()
        for _ in range(iterations):
            sync(); start = time.perf_counter_ns(); model(imu, tpd); sync()
            times.append((time.perf_counter_ns() - start) / 1e6)
    return float(np.percentile(times, 95))


def run_experiment(name, horizon, data, cfg):
    train_cfg = getattr(cfg.models, name)
    device = resolve_device(cfg.train.device)
    model = build_model(name, cfg)
    if name == TIME_SURFACE_NAME:
        base_path = cfg.output_dir / "checkpoints" / f"b1_imu_h{horizon}.pt"
        if not base_path.is_file():
            raise FileNotFoundError(f"time-surface 模型需要先训练 {base_path.name}")
        checkpoint = torch.load(base_path, map_location="cpu", weights_only=True)
        if checkpoint.get("model_name") != "b1_imu" or checkpoint.get("horizon") != horizon:
            raise ValueError(f"{base_path} 不是匹配 horizon 的 b1_imu checkpoint")
        model.load_base_state(checkpoint["model"])
    model = model.to(device)
    model = train_model(model, data["train"], data["val"], train_cfg, device)
    val_p = predict(model, data["val"], train_cfg.batch_size, device)
    threshold = best_threshold(data["val"].y, val_p)
    test_p = predict(model, data["test"], train_cfg.batch_size, device)
    row = {
        "model": name, "horizon": horizon,
        **binary_metrics(data["test"].y, test_p, threshold),
        "latency_p95_ms": latency_p95(model, data["test"], device),
    }
    path = cfg.output_dir / "checkpoints" / f"{name}_h{horizon}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save({"model_name": name, "horizon": horizon, "model": state, "threshold": threshold}, path)
    return row, test_p
