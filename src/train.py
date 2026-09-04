"""BCE 训练、早停、validation 选阈值、test 评估。"""
import csv
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .data_loader import is_right_bottom_xy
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


def make_loader(samples, model, batch_size, shuffle):
    if model.name == "b1_imu":
        arrays = (samples.imu, samples.y)
    elif model.name == "b2_tpd":
        arrays = (samples.tpd, samples.y)
    else:
        arrays = (samples.imu, samples.tpd, samples.y)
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_loss, best_state, stale = float("inf"), None, 0
    history = []
    for epoch in range(1, cfg.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss = run_epoch(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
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
    model.training_history = history
    return model


def latency_p95(model, sample, device, iterations=100):
    imu = torch.from_numpy(sample.imu[:1]).to(device) if model.name != "b2_tpd" else None
    tpd = torch.from_numpy(sample.tpd[:1]).to(device) if model.name != "b1_imu" else None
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
    model = build_model(name, cfg).to(device)
    model = train_model(model, data["train"], data["val"], train_cfg, device)
    history_path = cfg.output_dir / "history.csv"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("task", "model", "horizon", "epoch", "train_loss", "val_loss")
    write_header = not history_path.exists()
    with history_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if write_header:
            writer.writeheader()
        for item in model.training_history:
            writer.writerow({"task": data["test"].task, "model": name, "horizon": horizon, **item})
    val_p = predict(model, data["val"], train_cfg.batch_size, device)
    threshold = best_threshold(data["val"].y, val_p)
    test_p = predict(model, data["test"], train_cfg.batch_size, device)
    row = {
        "model": name, "task": data["test"].task, "horizon": horizon,
        **binary_metrics(data["test"].y, test_p, threshold),
        "latency_p95_ms": latency_p95(model, data["test"], device),
    }
    # 握持方式是分析字段，不参与模型输入；没有标注时记录为空。
    for style in ("wrap", "bottom"):
        grip = data["test"].grip_style
        if grip is None or data["test"].touch_x is None or data["test"].touch_y is None:
            row[f"right_bottom_{style}_n"] = 0
            row[f"right_bottom_{style}_recall"] = float("nan")
            continue
        mask = np.asarray(grip) == style
        mask &= np.asarray([
            is_right_bottom_xy(x, y, cfg.sensor)
            for x, y in zip(data["test"].touch_x, data["test"].touch_y)
        ])
        row[f"right_bottom_{style}_n"] = int(mask.sum())
        row[f"right_bottom_{style}_recall"] = (
            float(np.mean(test_p[mask] >= threshold)) if mask.any() else float("nan")
        )
    path = cfg.output_dir / "checkpoints" / f"{data['test'].task}_{name}_h{horizon}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save({
        "model_name": name, "task": data["test"].task, "horizon": horizon,
        "model": state, "threshold": threshold,
    }, path)
    return row, test_p
