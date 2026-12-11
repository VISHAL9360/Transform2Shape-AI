"""Lightweight, VRAM-safe LoRA adapters compatible with TRELLIS.2 Dense & Sparse DiT layers."""

import json
import math
import os
import sys
from typing import Dict, Iterable, List, Optional, Tuple

from .config import TRELLIS2_REPO_DIR, configure_runtime_env

configure_runtime_env()
if TRELLIS2_REPO_DIR not in sys.path:
    sys.path.insert(0, TRELLIS2_REPO_DIR)

from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.utils.checkpoint

from trellis2.modules import sparse as sp


TARGET_SUBMODULE_SUFFIXES: Tuple[str, ...] = (
    "self_attn.to_qkv",
    "self_attn.to_out",
    "cross_attn.to_q",
    "cross_attn.to_kv",
    "cross_attn.to_out",
    "mlp.mlp.0",
    "mlp.mlp.2",
)


class LoRALinear(nn.Module):
    """Wrap frozen nn.Linear / sp.SparseLinear with an FP32 low-rank trainable adapter."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
        adapter_scale: float = 1.0,
    ):
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad = False

        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)
        self.adapter_scale = float(adapter_scale)

        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        device = base_layer.weight.device
        self.lora_A = nn.Linear(self.in_features, self.rank, bias=False, device=device, dtype=torch.float32)
        self.lora_B = nn.Linear(self.rank, self.out_features, bias=False, device=device, dtype=torch.float32)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        base_out = self.base(x)
        if self.adapter_scale == 0.0:
            return base_out

        eff_scale = self.scaling * self.adapter_scale
        if isinstance(x, (sp.SparseTensor, sp.VarLenTensor)):
            h = self.drop(x.feats).to(dtype=torch.float32)
            delta = self.lora_B(self.lora_A(h)) * eff_scale
            return base_out.replace(base_out.feats + delta.to(dtype=base_out.feats.dtype))

        h = self.drop(x).to(dtype=torch.float32)
        delta = self.lora_B(self.lora_A(h)) * eff_scale
        return base_out + delta.to(dtype=base_out.dtype)


def _set_submodule(root: nn.Module, qualname: str, new_module: nn.Module) -> None:
    parts = qualname.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def inject_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    target_suffixes: Tuple[str, ...] = TARGET_SUBMODULE_SUFFIXES,
    enable_grad_checkpoint: bool = True,
    checkpoint_stride: int = 1,
) -> Dict[str, LoRALinear]:
    """Freeze entire model, optionally enable gradient checkpointing, and attach LoRA adapters."""
    for p in model.parameters():
        p.requires_grad = False

    if enable_grad_checkpoint and hasattr(model, "blocks"):
        stride = max(1, int(checkpoint_stride))
        for idx, blk in enumerate(model.blocks):
            if hasattr(blk, "use_checkpoint"):
                blk.use_checkpoint = (idx % stride == 0)

    targets: List[Tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            continue
        if isinstance(mod, nn.Linear) and any(name.endswith(sfx) for sfx in target_suffixes):
            targets.append((name, mod))

    injected: Dict[str, LoRALinear] = {}
    for name, mod in targets:
        wrapper = LoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout)
        _set_submodule(model, name, wrapper)
        injected[name] = wrapper

    return injected


def set_lora_scale(model: nn.Module, scale: float) -> int:
    """Dynamically toggle LoRA strength on a loaded model (0.0 disables, 1.0 restores)."""
    count = 0
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            mod.adapter_scale = float(scale)
            count += 1
    return count


def lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    """Return all trainable FP32 LoRA parameters in deterministic order."""
    params: List[nn.Parameter] = []
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            params.extend([mod.lora_A.weight, mod.lora_B.weight])
    return params


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (trainable_params, total_params)."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def save_lora_checkpoint(model: nn.Module, out_dir: str, meta: Optional[dict] = None) -> str:
    """Save only LoRA A/B weights cleanly as adapter_model.safetensors + adapter_config.json."""
    os.makedirs(out_dir, exist_ok=True)
    state: Dict[str, torch.Tensor] = {}
    rank, alpha, dropout = 16, 32.0, 0.05
    target_names: List[str] = []
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            rank = mod.rank
            alpha = mod.alpha
            target_names.append(name)
            state[f"{name}.lora_A.weight"] = mod.lora_A.weight.detach().cpu().contiguous()
            state[f"{name}.lora_B.weight"] = mod.lora_B.weight.detach().cpu().contiguous()

    weights_path = os.path.join(out_dir, "adapter_model.safetensors")
    save_file(state, weights_path)
    cfg = {
        "rank": rank,
        "alpha": alpha,
        "dropout": dropout,
        "num_adapters": len(target_names),
        "meta": meta or {},
    }
    with open(os.path.join(out_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return weights_path


def load_lora_into_model(model: nn.Module, adapter_dir: str, scale: float = 1.0) -> int:
    """Inject (if needed) and load LoRA adapter weights from adapter_dir onto a base model."""
    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    weights_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    existing = {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    if not existing:
        existing = inject_lora(
            model,
            rank=int(cfg.get("rank", 16)),
            alpha=float(cfg.get("alpha", 32.0)),
            dropout=0.0,
            enable_grad_checkpoint=False,
        )

    state = load_file(weights_path, device="cpu")
    loaded = 0
    for name, mod in existing.items():
        ka = f"{name}.lora_A.weight"
        kb = f"{name}.lora_B.weight"
        if ka in state and kb in state:
            with torch.no_grad():
                mod.lora_A.weight.copy_(state[ka].to(device=mod.lora_A.weight.device, dtype=mod.lora_A.weight.dtype))
                mod.lora_B.weight.copy_(state[kb].to(device=mod.lora_B.weight.device, dtype=mod.lora_B.weight.dtype))
            mod.adapter_scale = float(scale)
            loaded += 1
    return loaded
