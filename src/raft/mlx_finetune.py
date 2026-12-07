"""
Native Apple Silicon fine-tuning through ``mlx-lm`` (``raft ft:run --target mlx``).

Turns RAFT's chat-format training file into MLX ``train.jsonl`` / ``valid.jsonl``
(splitting ``<think>...</think>`` into ``reasoning_content`` when the model's
chat template expects it), writes ``lora_config.yaml``, and launches
``python -m mlx_lm lora -c lora_config.yaml`` (with optional ``--fuse``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from . import hx, state
from .interactive import bail
from .project import DatasetLike, dataset_paths

MLX_INSTALL_HINT = (
    "mlx-lm is not installed. Install it with:\n"
    "  pip install 'raft-ft[mlx]'  (Apple Silicon only)"
)


def split_think_message(msg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Strip ``name`` and, for assistant replies with a ``<think>...</think>``
    block, split it into ``reasoning_content`` and ``content``.
    """
    cleaned: Dict[str, Any] = {
        "role": msg["role"],
        "content": msg.get("content", ""),
    }
    if "reasoning_content" in msg:
        cleaned["reasoning_content"] = msg["reasoning_content"]
        return cleaned
    if msg["role"] == "assistant":
        content = str(cleaned["content"])
        if "</think>" in content:
            head, tail = content.split("</think>", 1)
            reasoning = head.replace("<think>", "", 1).strip()
            cleaned["reasoning_content"] = reasoning
            cleaned["content"] = tail.lstrip("\n")
    return cleaned


def _strip_name(msg: Dict[str, Any]) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = {
        "role": msg["role"],
        "content": msg.get("content", ""),
    }
    if "reasoning_content" in msg:
        cleaned["reasoning_content"] = msg["reasoning_content"]
    return cleaned


def needs_reasoning_field(model: str) -> bool:
    """
    Whether ``model``'s chat template expects ``reasoning_content`` rather than
    ``<think>...</think>`` inline in assistant content.
    """
    from .hf_finetune import fetch_chat_template, thinking_chat_template

    try:
        template = fetch_chat_template(model)
    except Exception:  # noqa: BLE001 -- offline or custom models keep inline <think>
        return False
    return thinking_chat_template(template) is not None


def _convert_rows(lines: List[str], split_reasoning: bool) -> List[str]:
    out: List[str] = []
    fn = split_think_message if split_reasoning else _strip_name
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        messages = [fn(m) for m in row.get("messages", [])]
        out.append(json.dumps({"messages": messages}, ensure_ascii=False))
    return out


def prepare_mlx_dataset(
    dataset: DatasetLike,
    model: str,
    run_dir: Path,
    thinking: bool = False,
) -> Tuple[Path, int, int]:
    """
    Convert RAFT's OpenAI-format JSONL into ``data_dir/{train,valid}.jsonl``.

    Returns:
        Tuple[Path, int, int]: ``(data_dir, n_train, n_valid)``.
    """
    paths = dataset_paths(dataset)
    source = paths.finetune_openai_path
    if not source.exists():
        bail(f"{source} not found -- run `{paths.command('ft:gen')}` first")

    raw_lines = [line for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not raw_lines:
        raise ValueError("the RAFT training file contains no examples")

    split_reasoning = thinking and needs_reasoning_field(model)
    rows = _convert_rows(raw_lines, split_reasoning)

    bench_rows: List[str] = []
    if paths.benchmark_openai_path.exists():
        bench_lines = [
            line for line in paths.benchmark_openai_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        if bench_lines:
            bench_rows = _convert_rows(bench_lines, split_reasoning)

    if bench_rows:
        train_rows = rows
        valid_rows = bench_rows
    elif len(rows) >= 10:
        n_val = max(1, len(rows) // 20)
        train_rows = rows[:-n_val]
        valid_rows = rows[-n_val:]
    else:
        train_rows = rows
        valid_rows = rows[-min(2, len(rows)) :]

    data_dir = run_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "train.jsonl").write_text("\n".join(train_rows) + "\n", encoding="utf-8")
    (data_dir / "valid.jsonl").write_text("\n".join(valid_rows) + "\n", encoding="utf-8")
    return data_dir, len(train_rows), len(valid_rows)


def build_mlx_config(
    model: str,
    data_dir: Path,
    adapter_dir: Path,
    n_train: int,
    overrides: Dict[str, Any],
) -> Dict[str, Any]:
    """Build an ``mlx_lm lora`` configuration dictionary from RAFT defaults + overrides."""
    batch_size = int(
        overrides.get("batch_size") or overrides.get("per_device_batch_size") or 1
    )
    grad_accum = int(
        overrides.get("grad_accumulation_steps")
        or overrides.get("gradient_accumulation")
        or overrides.get("gradient_accumulation_steps")
        or 4
    )
    learning_rate = float(overrides.get("learning_rate") or 1e-5)
    max_seq_length = int(
        overrides.get("max_seq_length") or overrides.get("max_length") or 8192
    )
    num_layers = int(
        overrides["num_layers"] if overrides.get("num_layers") is not None else 16
    )
    grad_checkpoint = bool(overrides.get("grad_checkpoint", True))
    mask_prompt = bool(overrides.get("mask_prompt", True))

    rank = int(overrides.get("lora_r") or overrides.get("lora_rank") or 16)
    alpha = float(overrides.get("lora_alpha") or rank * 2)
    scale = float(overrides.get("lora_scale") or (alpha / max(1, rank)))
    dropout = float(overrides.get("lora_dropout") or 0.0)

    if overrides.get("iters") is not None:
        iters = max(1, int(overrides["iters"]))
    else:
        epochs = float(overrides.get("epochs") or os.environ.get("RAFT_EPOCHS") or 2)
        iters = max(1, round(epochs * n_train / max(1, batch_size)))

    steps_per_report = int(overrides.get("steps_per_report") or 10)
    steps_per_eval = int(overrides.get("steps_per_eval") or max(20, iters // 5))
    save_every = int(overrides.get("save_every") or max(50, iters // 4))
    seed = int(overrides.get("seed") or 42)

    return {
        "model": model,
        "train": True,
        "fine_tune_type": "lora",
        "data": str(data_dir),
        "adapter_path": str(adapter_dir),
        "batch_size": batch_size,
        "grad_accumulation_steps": grad_accum,
        "learning_rate": learning_rate,
        "max_seq_length": max_seq_length,
        "num_layers": num_layers,
        "grad_checkpoint": grad_checkpoint,
        "mask_prompt": mask_prompt,
        "lora_parameters": {
            "rank": rank,
            "scale": scale,
            "dropout": dropout,
        },
        "iters": iters,
        "steps_per_report": steps_per_report,
        "steps_per_eval": steps_per_eval,
        "save_every": save_every,
        "seed": seed,
    }


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return json.dumps(str(value))


def dump_yaml(config: Dict[str, Any]) -> str:
    """Serialize a shallow config dictionary (scalars + 1-level dicts) to YAML."""
    lines: List[str] = []
    for key, value in config.items():
        if isinstance(value, dict):
            lines.append(f"{key}:")
            for sub_key, sub_val in value.items():
                lines.append(f"  {sub_key}: {_yaml_scalar(sub_val)}")
        else:
            lines.append(f"{key}: {_yaml_scalar(value)}")
    return "\n".join(lines) + "\n"


def require_mlx_lm() -> None:
    """Verify ``mlx_lm`` is importable before launching a training subprocess."""
    try:
        import mlx_lm  # noqa: F401
    except ImportError as exc:
        bail(f"{MLX_INSTALL_HINT}\n  ({exc})")


def run_mlx_finetune(
    dataset: DatasetLike,
    model: str,
    overrides: Dict[str, Any] | None = None,
    dry_run: bool = False,
) -> Dict[str, str]:
    """
    Fine-tune ``model`` on Apple Silicon using ``mlx-lm``.

    Returns:
        Dict[str, str]: Metadata dict with ``model``, ``backend``, ``base_model``,
        and ``adapter_path`` (or ``{}`` on dry-run).
    """
    opts = dict(overrides or {})
    fuse = bool(opts.pop("fuse", False))
    paths = dataset_paths(dataset)
    meta = state.load_meta(paths)
    thinking = bool(meta.get("thinking"))

    run_dir = paths.mlx_run_path
    run_dir.mkdir(parents=True, exist_ok=True)
    data_dir, n_train, n_valid = prepare_mlx_dataset(paths, model, run_dir, thinking=thinking)
    adapter_dir = Path(str(opts.pop("adapter_path", run_dir / "adapters"))).expanduser().resolve()
    adapter_dir.mkdir(parents=True, exist_ok=True)

    config = build_mlx_config(model, data_dir, adapter_dir, n_train, opts)
    config_path = run_dir / "lora_config.yaml"
    config_path.write_text(dump_yaml(config), encoding="utf-8")

    lora_cmd = [sys.executable, "-m", "mlx_lm", "lora", "-c", str(config_path)]
    fused_dir = run_dir / "fused"
    fuse_cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "fuse",
        "--model",
        model,
        "--adapter-path",
        str(adapter_dir),
        "--save-path",
        str(fused_dir),
    ]

    hx.step(
        f"MLX LoRA on Apple Silicon: {n_train} train / {n_valid} valid examples, "
        f"{config['iters']} iters, rank {config['lora_parameters']['rank']}, "
        f"{config['num_layers']} layers"
    )
    hx.say(f"MLX run directory: {run_dir}")
    if dry_run:
        hx.say("dry run: " + " ".join(lora_cmd))
        if fuse:
            hx.say("dry run: " + " ".join(fuse_cmd))
        return {}

    require_mlx_lm()
    try:
        subprocess.run(lora_cmd, cwd=run_dir, check=True)
        if fuse:
            hx.step(f"fusing adapter into {fused_dir}")
            subprocess.run(fuse_cmd, cwd=run_dir, check=True)
    except subprocess.CalledProcessError as exc:
        bail(f"the MLX finetune failed (exit status {exc.returncode})")

    served_model = str(fused_dir if fuse else adapter_dir)
    info = {
        "model": served_model,
        "backend": "mlx",
        "base_model": model,
        "adapter_path": str(adapter_dir),
    }
    state.record_finetuned_model(
        paths,
        served_model,
        "mlx",
        base_model=model,
        adapter_path=str(adapter_dir),
    )
    hx.ok(f"done — MLX {'fused model' if fuse else 'LoRA adapter'} is in {served_model}")
    return info
