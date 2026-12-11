"""VRAM-safe, anti-overfitting Flow Matching LoRA trainer for TRELLIS.2 on 12 GB RTX 3060.

Supports all three 512px/64^3 generative stages:
  - ss_flow:       SparseStructureFlowModel (dense 16^3 x 8)
  - shape_slat:    ElasticSLatFlowModel 512 (sparse 32^3 x 32)
  - tex_slat:      ElasticSLatFlowModel 512 (sparse 32^3 x 32 conditioned on concat shape_slat)
"""

import argparse
from contextlib import nullcontext
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

from .config import TRELLIS2_MODEL_DIR, TRELLIS2_REPO_DIR, configure_runtime_env

configure_runtime_env()
if TRELLIS2_REPO_DIR not in sys.path:
    sys.path.insert(0, TRELLIS2_REPO_DIR)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from trellis2 import models
from trellis2.modules import sparse as sp

from .lora import count_parameters, inject_lora, lora_parameters, save_lora_checkpoint


DATA_ROOT = r"G:\t2s_datasets\processed_lora"
OUT_ROOT = r"G:\vishal k\transform2shape\lora_weights"
PIPELINE_JSON = os.path.join(TRELLIS2_MODEL_DIR, "pipeline.json")

STAGE_SPECS = {
    "ss_flow": {
        "ckpt_rel": os.path.join("ckpts", "ss_flow_img_dit_1_3B_64_bf16"),
        "t_schedule": "logit_normal",
        "max_tokens": 8192,
        "auto_lr": 3e-5,
        "auto_epochs": 5,
    },
    "shape_slat": {
        "ckpt_rel": os.path.join("ckpts", "slat_flow_img2shape_dit_1_3B_512_bf16"),
        "t_schedule": "uniform",
        "max_tokens": 8192,
        "auto_lr": 3.5e-5,
        "auto_epochs": 5,
    },
    "tex_slat": {
        "ckpt_rel": os.path.join("ckpts", "slat_flow_imgshape2tex_dit_1_3B_512_bf16"),
        "t_schedule": "uniform",
        "max_tokens": 8192,
        "auto_lr": 5e-5,
        "auto_epochs": 6,
    },
}


def load_pipeline_normalizations() -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Read exact shape & texture latent mean/std tensors from TRELLIS.2-4B/pipeline.json."""
    with open(PIPELINE_JSON, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    args = cfg["args"]
    s_norm = args["shape_slat_normalization"]
    t_norm = args["tex_slat_normalization"]
    s_mean = torch.tensor(s_norm["mean"], dtype=torch.float32).reshape(1, -1)
    s_std = torch.tensor(s_norm["std"], dtype=torch.float32).reshape(1, -1)
    t_mean = torch.tensor(t_norm["mean"], dtype=torch.float32).reshape(1, -1)
    t_std = torch.tensor(t_norm["std"], dtype=torch.float32).reshape(1, -1)
    return (s_mean, s_std), (t_mean, t_std)


class PrecomputedLatentDataset:
    """Loads pre-encoded TRELLIS.2 latents and DINOv3 patch tokens directly from SSD/HDD cache."""

    def __init__(self, data_root: str, split: str, max_tokens: int = 8192):
        manifest_path = os.path.join(data_root, "manifest.csv")
        df = pd.read_csv(manifest_path)
        df = df[(df["status"] == "ok") & (df["split"] == split) & (df["num_tokens"] <= max_tokens)].copy()
        self.data_root = data_root
        self.items: List[dict] = df.to_dict(orient="records")
        if not self.items:
            raise RuntimeError(f"No valid items found in {manifest_path} for split={split}")

    def __len__(self) -> int:
        return len(self.items)

    def load_item(self, idx: int, view_idx: Optional[int] = None, rng: Optional[np.random.Generator] = None) -> dict:
        rec = self.items[idx]
        uid = str(rec["uid"])
        lat_p = os.path.join(self.data_root, "latents", f"{uid}.npz")
        dino_p = os.path.join(self.data_root, "dinov3", f"{uid}.npz")
        with np.load(lat_p) as lnpz:
            ss_z = torch.from_numpy(lnpz["ss_z"]).float()
            shape_coords = torch.from_numpy(lnpz["shape_coords"]).int()
            shape_feats = torch.from_numpy(lnpz["shape_feats"]).float()
            pbr_feats = torch.from_numpy(lnpz["pbr_feats"]).float()
        with np.load(dino_p) as dnpz:
            cond_all = dnpz["cond_feats"]  # [V, L, 1024] float16
            if view_idx is None:
                v = int(rng.integers(0, cond_all.shape[0])) if rng is not None else 0
            else:
                v = int(view_idx) % int(cond_all.shape[0])
            cond = torch.from_numpy(cond_all[v]).float()
        return {
            "uid": uid,
            "ss_z": ss_z,
            "shape_coords": shape_coords,
            "shape_feats": shape_feats,
            "pbr_feats": pbr_feats,
            "cond": cond,
        }


def _sample_t(stage: str, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    sched = STAGE_SPECS[stage]["t_schedule"]
    if sched == "logit_normal":
        u = torch.randn((1,), generator=generator)
        return torch.sigmoid(1.0 + 1.0 * u).clamp(1e-4, 1.0 - 1e-4)
    return torch.rand((1,), generator=generator).clamp(1e-4, 1.0 - 1e-4)


def compute_stage_loss(
    stage: str,
    model: torch.nn.Module,
    sample: dict,
    shape_norm: Tuple[torch.Tensor, torch.Tensor],
    tex_norm: Tuple[torch.Tensor, torch.Tensor],
    p_uncond: float,
    t_override: Optional[float] = None,
    noise_seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    sigma_min: float = 1e-5,
) -> torch.Tensor:
    """Compute exact TRELLIS.2 Flow Matching MSE loss for one micro-sample."""
    device = "cuda"
    cond = sample["cond"].unsqueeze(0).to(device=device, dtype=torch.float32)  # [1, L, 1024]
    if p_uncond > 0.0 and rng is not None and float(rng.random()) < p_uncond:
        cond = torch.zeros_like(cond)

    g_cpu = torch.Generator()
    if noise_seed is not None:
        g_cpu.manual_seed(int(noise_seed))

    if t_override is not None:
        t = torch.tensor([float(t_override)], device=device, dtype=torch.float32)
    else:
        t = _sample_t(stage, generator=g_cpu if noise_seed is not None else None).to(device)

    t_cond = t * 1000.0

    if stage == "ss_flow":
        x_0 = sample["ss_z"].unsqueeze(0).to(device=device, dtype=torch.float32)
        noise = torch.randn(x_0.shape, generator=g_cpu if noise_seed is not None else None, dtype=torch.float32).to(device)
        tv = t.view(1, 1, 1, 1, 1)
        x_t = ((1.0 - tv) * x_0 + (sigma_min + (1.0 - sigma_min) * tv) * noise).requires_grad_(True)
        target = (1.0 - sigma_min) * noise - x_0
        pred = model(x_t, t_cond, cond)
        return F.mse_loss(pred.float(), target.float())

    coords = sample["shape_coords"]
    batch_coords = torch.cat([torch.zeros((coords.shape[0], 1), dtype=torch.int32), coords], dim=1).to(device)

    s_mean, s_std = shape_norm[0].to(device), shape_norm[1].to(device)
    s_x0 = (sample["shape_feats"].to(device=device, dtype=torch.float32) - s_mean) / s_std

    if stage == "shape_slat":
        x_0_f = s_x0
        noise_f = torch.randn(x_0_f.shape, generator=g_cpu if noise_seed is not None else None, dtype=torch.float32).to(device)
        ts = t.view(1, 1)
        x_t_f = ((1.0 - ts) * x_0_f + (sigma_min + (1.0 - sigma_min) * ts) * noise_f).requires_grad_(True)
        target_f = (1.0 - sigma_min) * noise_f - x_0_f
        x_t = sp.SparseTensor(feats=x_t_f, coords=batch_coords)
        pred = model(x_t, t_cond, cond)
        return F.mse_loss(pred.feats.float(), target_f.float())

    if stage == "tex_slat":
        t_mean, t_std = tex_norm[0].to(device), tex_norm[1].to(device)
        x_0_f = (sample["pbr_feats"].to(device=device, dtype=torch.float32) - t_mean) / t_std
        noise_f = torch.randn(x_0_f.shape, generator=g_cpu if noise_seed is not None else None, dtype=torch.float32).to(device)
        ts = t.view(1, 1)
        x_t_f = ((1.0 - ts) * x_0_f + (sigma_min + (1.0 - sigma_min) * ts) * noise_f).requires_grad_(True)
        target_f = (1.0 - sigma_min) * noise_f - x_0_f
        x_t = sp.SparseTensor(feats=x_t_f, coords=batch_coords)
        concat_cond = sp.SparseTensor(feats=s_x0, coords=batch_coords)
        pred = model(x_t, t_cond, cond, concat_cond=concat_cond)
        return F.mse_loss(pred.feats.float(), target_f.float())

    raise ValueError(f"Unknown stage: {stage}")


@torch.no_grad()
def evaluate_validation(
    stage: str,
    model: torch.nn.Module,
    val_ds: PrecomputedLatentDataset,
    shape_norm: Tuple[torch.Tensor, torch.Tensor],
    tex_norm: Tuple[torch.Tensor, torch.Tensor],
    val_t_grid: Tuple[float, ...] = (0.2, 0.45, 0.7, 0.9),
) -> float:
    """Compute low-variance deterministic Flow Matching MSE over all unseen validation objects."""
    model.eval()
    prev_ckpt = []
    if hasattr(model, "blocks"):
        for blk in model.blocks:
            prev_ckpt.append(getattr(blk, "use_checkpoint", False))
            if hasattr(blk, "use_checkpoint"):
                blk.use_checkpoint = False
    losses: List[float] = []
    try:
        for i in range(len(val_ds)):
            for v_idx, t_val in enumerate(val_t_grid):
                sample = val_ds.load_item(i, view_idx=v_idx)
                loss = compute_stage_loss(
                    stage=stage,
                    model=model,
                    sample=sample,
                    shape_norm=shape_norm,
                    tex_norm=tex_norm,
                    p_uncond=0.0,
                    t_override=t_val,
                    noise_seed=10000 + i * 37 + v_idx,
                )
                losses.append(float(loss.item()))
    finally:
        if hasattr(model, "blocks"):
            for blk, orig in zip(model.blocks, prev_ckpt):
                if hasattr(blk, "use_checkpoint"):
                    blk.use_checkpoint = orig
        model.train()
    return float(np.mean(losses)) if losses else float("nan")


def train_stage(args: argparse.Namespace) -> dict:
    spec = STAGE_SPECS[args.stage]
    ckpt_path = os.path.join(TRELLIS2_MODEL_DIR, spec["ckpt_rel"])
    out_dir = os.path.join(args.out_root, args.stage)
    best_dir = os.path.join(out_dir, "best")
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n=== Initializing stage='{args.stage}' from {ckpt_path} ===", flush=True)
    torch.cuda.reset_peak_memory_stats()
    model = models.from_pretrained(ckpt_path).cuda()

    injected = inject_lora(
        model,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        enable_grad_checkpoint=True,
        checkpoint_stride=args.ckpt_stride,
    )
    trainable_params, total_params = count_parameters(model)
    print(
        f"[{args.stage}] Injected {len(injected)} LoRA modules (rank={args.rank}, alpha={args.alpha}); "
        f"trainable={trainable_params:,} / {total_params:,} ({100.0 * trainable_params / total_params:.2f}%)",
        flush=True,
    )

    shape_norm, tex_norm = load_pipeline_normalizations()
    train_ds = PrecomputedLatentDataset(args.data_root, split="train", max_tokens=args.max_tokens)
    val_ds = PrecomputedLatentDataset(args.data_root, split="val", max_tokens=args.max_tokens)
    print(f"[{args.stage}] train objects={len(train_ds)}, val objects={len(val_ds)}", flush=True)

    # Measure exact step-0 baseline validation loss (LoRA B == 0 -> exact pretrained model)
    val_t_grid = (0.2, 0.45, 0.7, 0.9) if not args.micro_check else (0.35, 0.70)
    val_baseline = evaluate_validation(args.stage, model, val_ds, shape_norm, tex_norm, val_t_grid=val_t_grid)
    best_val = val_baseline
    print(f"[{args.stage}] Step 0 (exact pretrained) val_mse = {val_baseline:.6f}", flush=True)

    params = lora_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    steps_per_epoch = max(1, math.ceil(len(train_ds) / args.grad_accum))
    total_opt_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_epoch
    warmup_steps = max(2, int(round(total_opt_steps * 0.12)))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = float(step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    rng = np.random.default_rng(args.seed)
    history = [{"epoch": 0, "opt_step": 0, "train_mse": None, "val_mse": val_baseline, "lr": args.lr}]
    save_lora_checkpoint(model, best_dir, meta={"stage": args.stage, "epoch": 0, "val_mse": val_baseline})

    opt_step = 0
    bad_evals = 0
    t_start = time.perf_counter()

    model.train()
    if args.micro_check:
        # 10-microstep VRAM + gradient flow check cleanly across real data
        optimizer.zero_grad(set_to_none=True)
        m_losses = []
        n_micro = min(10, len(train_ds))
        nonzero_grads = 0
        blk0_grad = False
        blk_last_grad = False
        for m_i in range(n_micro):
            sample = train_ds.load_item(m_i % len(train_ds), rng=rng)
            loss = compute_stage_loss(args.stage, model, sample, shape_norm, tex_norm, p_uncond=args.p_uncond, rng=rng)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss on micro-step {m_i}: {loss}")
            (loss / 4.0).backward()
            m_losses.append(float(loss.item()))
            if m_i == min(4, n_micro - 1):
                nonzero_grads = sum(1 for p in params if p.grad is not None and float(p.grad.abs().max()) > 0.0)
                blk0_grad = any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in model.blocks[0].parameters() if p.requires_grad)
                blk_last_grad = any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in model.blocks[-1].parameters() if p.requires_grad)
            if (m_i + 1) % 4 == 0 or (m_i + 1) == n_micro:
                grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError(f"Non-finite grad_norm={grad_norm}")
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        print(
            f"[{args.stage}][MICRO-CHECK PASS] steps={n_micro} mean_loss={np.mean(m_losses):.6f} "
            f"peak_vram={peak_gb:.2f} GB, nonzero_grads={nonzero_grads}/{len(params)}, blk0={blk0_grad}, blk_last={blk_last_grad}",
            flush=True,
        )
        del model, optimizer
        torch.cuda.empty_cache()
        return {
            "stage": args.stage,
            "micro_check": "PASS",
            "mean_loss": float(np.mean(m_losses)),
            "peak_vram_gb": round(peak_gb, 3),
            "nonzero_grads": nonzero_grads,
            "blk0_grad": blk0_grad,
            "blk_last_grad": blk_last_grad,
        }

    stopped_early = False
    for epoch in range(1, args.epochs + 1):
        perm = rng.permutation(len(train_ds))
        epoch_losses: List[float] = []
        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        t_ep = time.perf_counter()

        for step_in_ep, ds_idx in enumerate(perm):
            sample = train_ds.load_item(int(ds_idx), rng=rng)
            loss = compute_stage_loss(args.stage, model, sample, shape_norm, tex_norm, p_uncond=args.p_uncond, rng=rng)
            if not torch.isfinite(loss):
                print(f"[{args.stage}][warn] Skipping non-finite loss on {sample['uid']}", flush=True)
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                continue

            (loss / float(args.grad_accum)).backward()
            epoch_losses.append(float(loss.item()))
            accum_count += 1

            is_last = (step_in_ep + 1 == len(perm))
            if accum_count == args.grad_accum or is_last:
                if accum_count != args.grad_accum and accum_count > 0:
                    # Rescale remaining tail gradients evenly
                    scale_fix = float(args.grad_accum) / float(accum_count)
                    for p in params:
                        if p.grad is not None:
                            p.grad.mul_(scale_fix)
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                opt_step += 1

            if args.max_steps > 0 and opt_step >= args.max_steps:
                break

        train_mse = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        val_mse = evaluate_validation(args.stage, model, val_ds, shape_norm, tex_norm, val_t_grid=val_t_grid)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        improved = val_mse < best_val - 1e-5
        if improved:
            best_val = val_mse
            bad_evals = 0
            save_lora_checkpoint(
                model,
                best_dir,
                meta={
                    "stage": args.stage,
                    "epoch": epoch,
                    "opt_step": opt_step,
                    "train_mse": train_mse,
                    "val_mse": val_mse,
                    "val_baseline": val_baseline,
                },
            )
            tag = "BEST*"
        else:
            bad_evals += 1
            tag = f"no-imp({bad_evals}/{args.patience})"

        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        print(
            f"[{args.stage}] Epoch {epoch}/{args.epochs} (step={opt_step}) | "
            f"train_mse={train_mse:.6f} | val_mse={val_mse:.6f} (base={val_baseline:.6f}) | "
            f"lr={cur_lr:.2e} | peak_vram={peak_gb:.2f}GB | dt={time.perf_counter()-t_ep:.1f}s | {tag}",
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "opt_step": opt_step,
                "train_mse": round(train_mse, 6),
                "val_mse": round(val_mse, 6),
                "lr": cur_lr,
                "is_best": improved,
            }
        )
        if bad_evals >= args.patience:
            print(f"[{args.stage}] Early stopping triggered at epoch {epoch} (preventing overfit).", flush=True)
            stopped_early = True
            break
        if args.max_steps > 0 and opt_step >= args.max_steps:
            break

    metrics = {
        "stage": args.stage,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "train_objects": len(train_ds),
        "val_objects": len(val_ds),
        "val_baseline": round(val_baseline, 6),
        "best_val_mse": round(best_val, 6),
        "val_improvement_pct": round(100.0 * (val_baseline - best_val) / max(val_baseline, 1e-8), 3),
        "stopped_early": stopped_early,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "duration_s": round(time.perf_counter() - t_start, 2),
        "best_adapter_dir": best_dir,
        "history": history,
    }
    with open(os.path.join(out_dir, "training_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    del model, optimizer
    torch.cuda.empty_cache()
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Anti-overfit LoRA training for TRELLIS.2 on RTX 3060.")
    parser.add_argument("--stage", required=True, choices=["ss_flow", "shape_slat", "tex_slat", "all"])
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--out-root", default=OUT_ROOT)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--p-uncond", type=float, default=0.10)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--ckpt-stride", type=int, default=1, help="Enable gradient checkpointing every K-th transformer block (1=all, stays <4 GB VRAM).")
    parser.add_argument("--auto-schedule", action="store_true", help="Use per-stage calibrated LR & epochs from STAGE_SPECS.")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--micro-check", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    stages = ["ss_flow", "shape_slat", "tex_slat"] if args.stage == "all" else [args.stage]
    summary = []
    for st in stages:
        st_args = argparse.Namespace(**vars(args))
        st_args.stage = st
        if args.auto_schedule and not args.micro_check:
            st_args.lr = STAGE_SPECS[st]["auto_lr"]
            st_args.epochs = STAGE_SPECS[st]["auto_epochs"]
        res = train_stage(st_args)
        summary.append(res)

    sum_path = os.path.join(args.out_root, "all_stages_summary.json" if not args.micro_check else "micro_check_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
