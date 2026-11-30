from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .inference import END_OF_TEXT, load_model_from_checkpoint
from .model import TransformerConfig, TransformerLM
from .tokenizer import load_bpe


_EXPORTED_FILES = (
    "config.json",
    "export_metadata.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "pytorch_model.bin",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "vocab.json",
)


def _reorder_rope_dimensions(
    weight: Tensor,
    num_heads: int,
    head_dim: int,
) -> Tensor:
    """Convert adjacent RoPE pairs to Hugging Face Llama's split-half layout."""
    if weight.shape[0] != num_heads * head_dim:
        raise ValueError(
            f"projection has {weight.shape[0]} output rows, expected "
            f"{num_heads * head_dim}"
        )
    if head_dim % 2 != 0:
        raise ValueError("head_dim must be even")

    permutation = torch.cat(
        (
            torch.arange(0, head_dim, 2),
            torch.arange(1, head_dim, 2),
        )
    )
    heads = weight.reshape(num_heads, head_dim, weight.shape[1])
    return heads[:, permutation, :].reshape_as(weight).contiguous()


def convert_state_dict(
    state_dict: dict[str, Tensor],
    config: TransformerConfig,
) -> dict[str, Tensor]:
    """Convert the project's TransformerLM weights to LlamaForCausalLM keys."""
    if config.d_ff is None:
        raise ValueError("model config must define d_ff")

    converted: dict[str, Tensor] = {
        "model.embed_tokens.weight": state_dict["token_embeddings.weight"],
        "model.norm.weight": state_dict["final_norm.weight"],
    }
    head_dim = config.d_model // config.num_heads
    consumed = {
        "token_embeddings.weight",
        "final_norm.weight",
        "lm_head.weight",
    }

    for layer_index in range(config.num_layers):
        source = f"layers.{layer_index}"
        target = f"model.layers.{layer_index}"
        fused_qkv = state_dict[f"{source}.attention.qkv_projection.weight"]
        expected_qkv_shape = (3 * config.d_model, config.d_model)
        if tuple(fused_qkv.shape) != expected_qkv_shape:
            raise ValueError(
                f"layer {layer_index} QKV weight has shape "
                f"{tuple(fused_qkv.shape)}, expected {expected_qkv_shape}"
            )

        query, key, value = fused_qkv.chunk(3, dim=0)
        converted[f"{target}.self_attn.q_proj.weight"] = (
            _reorder_rope_dimensions(query, config.num_heads, head_dim)
        )
        converted[f"{target}.self_attn.k_proj.weight"] = (
            _reorder_rope_dimensions(key, config.num_heads, head_dim)
        )
        converted[f"{target}.self_attn.v_proj.weight"] = value.contiguous()
        converted[f"{target}.self_attn.o_proj.weight"] = state_dict[
            f"{source}.attention.output_projection.weight"
        ]
        converted[f"{target}.input_layernorm.weight"] = state_dict[
            f"{source}.attention_norm.weight"
        ]
        converted[f"{target}.post_attention_layernorm.weight"] = state_dict[
            f"{source}.mlp_norm.weight"
        ]
        converted[f"{target}.mlp.gate_proj.weight"] = state_dict[
            f"{source}.mlp.gate_projection.weight"
        ]
        converted[f"{target}.mlp.up_proj.weight"] = state_dict[
            f"{source}.mlp.up_projection.weight"
        ]
        converted[f"{target}.mlp.down_proj.weight"] = state_dict[
            f"{source}.mlp.down_projection.weight"
        ]

        consumed.update(
            {
                f"{source}.attention.qkv_projection.weight",
                f"{source}.attention.output_projection.weight",
                f"{source}.attention_norm.weight",
                f"{source}.mlp_norm.weight",
                f"{source}.mlp.gate_projection.weight",
                f"{source}.mlp.up_projection.weight",
                f"{source}.mlp.down_projection.weight",
            }
        )

    if not config.tie_embeddings:
        converted["lm_head.weight"] = state_dict["lm_head.weight"]

    missing = consumed - state_dict.keys()
    unexpected = state_dict.keys() - consumed
    if missing:
        raise ValueError(f"checkpoint is missing parameters: {sorted(missing)}")
    if unexpected:
        raise ValueError(
            f"checkpoint contains unsupported parameters: {sorted(unexpected)}"
        )

    return {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in converted.items()
    }


def build_llama_config(
    config: TransformerConfig,
    *,
    eos_token_id: int,
    torch_dtype: str,
) -> dict[str, Any]:
    """Build the Hugging Face Llama config consumed by vLLM."""
    if config.d_ff is None:
        raise ValueError("model config must define d_ff")
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": config.vocab_size,
        "hidden_size": config.d_model,
        "intermediate_size": config.d_ff,
        "num_hidden_layers": config.num_layers,
        "num_attention_heads": config.num_heads,
        "num_key_value_heads": config.num_heads,
        "head_dim": config.d_model // config.num_heads,
        "hidden_act": "silu",
        "max_position_embeddings": config.context_length,
        "initializer_range": 0.02,
        "rms_norm_eps": config.norm_eps,
        "rope_theta": config.rope_theta,
        "rope_scaling": None,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "mlp_bias": False,
        "pretraining_tp": 1,
        "tie_word_embeddings": config.tie_embeddings,
        "use_cache": True,
        "bos_token_id": eos_token_id,
        "eos_token_id": eos_token_id,
        "pad_token_id": eos_token_id,
        "torch_dtype": torch_dtype,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output:
        json.dump(payload, output, ensure_ascii=False, indent=2)
        output.write("\n")


def _prepare_output_directory(output_path: Path, overwrite: bool) -> None:
    output_path.mkdir(parents=True, exist_ok=True)
    existing = [path for path in output_path.iterdir()]
    if not existing:
        return
    if not overwrite:
        raise FileExistsError(
            f"output directory is not empty: {output_path}; use --overwrite"
        )

    for filename in _EXPORTED_FILES:
        path = output_path / filename
        if path.is_file():
            path.unlink()


def _save_weights(
    state_dict: dict[str, Tensor],
    output_path: Path,
    weight_format: str,
) -> Path:
    if weight_format == "pt":
        weight_path = output_path / "pytorch_model.bin"
        torch.save(state_dict, weight_path)
        return weight_path

    try:
        from safetensors.torch import save_file
    except ImportError as error:
        raise RuntimeError(
            "safetensors is not installed; install it or use --weight-format pt"
        ) from error

    weight_path = output_path / "model.safetensors"
    save_file(state_dict, weight_path)
    return weight_path


def _export_tokenizer_files(
    output_path: Path,
    vocab_path: Path,
    merges_path: Path,
    *,
    eos_token: str,
    eos_token_id: int,
    context_length: int,
) -> None:
    if vocab_path.resolve() != (output_path / "vocab.json").resolve():
        shutil.copy2(vocab_path, output_path / "vocab.json")
    if merges_path.resolve() != (output_path / "merges.txt").resolve():
        shutil.copy2(merges_path, output_path / "merges.txt")

    _write_json(
        output_path / "tokenizer_config.json",
        {
            "tokenizer_class": "GPT2Tokenizer",
            "vocab_file": "vocab.json",
            "merges_file": "merges.txt",
            "add_prefix_space": False,
            "add_bos_token": False,
            "bos_token": eos_token,
            "eos_token": eos_token,
            "pad_token": eos_token,
            "unk_token": eos_token,
            "model_max_length": context_length,
            "clean_up_tokenization_spaces": True,
        },
    )
    _write_json(
        output_path / "special_tokens_map.json",
        {
            "bos_token": eos_token,
            "eos_token": eos_token,
            "pad_token": eos_token,
            "unk_token": eos_token,
        },
    )
    _write_json(
        output_path / "generation_config.json",
        {
            "bos_token_id": eos_token_id,
            "eos_token_id": eos_token_id,
            "pad_token_id": eos_token_id,
            "do_sample": False,
        },
    )


def export_checkpoint_to_vllm(
    checkpoint_path: str | Path,
    output_path: str | Path,
    *,
    vocab_path: str | Path,
    merges_path: str | Path,
    eos_token: str = END_OF_TEXT,
    weight_format: str = "pt",
    overwrite: bool = False,
) -> Path:
    """Export a training checkpoint as a Hugging Face Llama model directory."""
    if weight_format not in {"pt", "safetensors"}:
        raise ValueError("weight_format must be 'pt' or 'safetensors'")

    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    vocab_path = Path(vocab_path)
    merges_path = Path(merges_path)
    model, completed_steps = load_model_from_checkpoint(
        checkpoint_path,
        device="cpu",
    )
    if not isinstance(model, TransformerLM):
        raise TypeError("checkpoint did not produce a TransformerLM")

    vocab, _ = load_bpe(vocab_path, merges_path)
    if len(vocab) != model.config.vocab_size:
        raise ValueError(
            f"tokenizer vocabulary size {len(vocab)} does not match model "
            f"vocabulary size {model.config.vocab_size}"
        )
    eos_bytes = eos_token.encode("utf-8")
    eos_ids = [
        token_id for token_id, token_bytes in vocab.items()
        if token_bytes == eos_bytes
    ]
    if not eos_ids:
        raise ValueError(f"tokenizer vocabulary does not contain {eos_token!r}")
    eos_token_id = min(eos_ids)

    _prepare_output_directory(output_path, overwrite)
    converted_state = convert_state_dict(model.state_dict(), model.config)
    torch_dtype = str(next(model.parameters()).dtype).removeprefix("torch.")
    _save_weights(converted_state, output_path, weight_format)

    _write_json(
        output_path / "config.json",
        build_llama_config(
            model.config,
            eos_token_id=eos_token_id,
            torch_dtype=torch_dtype,
        ),
    )
    _export_tokenizer_files(
        output_path,
        vocab_path,
        merges_path,
        eos_token=eos_token,
        eos_token_id=eos_token_id,
        context_length=model.config.context_length,
    )
    _write_json(
        output_path / "export_metadata.json",
        {
            "source_checkpoint": str(checkpoint_path.resolve()),
            "completed_steps": completed_steps,
            "architecture": "LlamaForCausalLM",
            "weight_format": weight_format,
            "qk_rope_reordered": True,
            "eos_token": eos_token,
            "eos_token_id": eos_token_id,
        },
    )
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a training checkpoint for vLLM/Hugging Face.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, default=Path("vocab.json"))
    parser.add_argument("--merges", type=Path, default=Path("merges.txt"))
    parser.add_argument("--eos-token", default=END_OF_TEXT)
    parser.add_argument(
        "--weight-format",
        choices=("pt", "safetensors"),
        default="pt",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    export_checkpoint_to_vllm(
        args.checkpoint,
        args.output,
        vocab_path=args.vocab,
        merges_path=args.merges,
        eos_token=args.eos_token,
        weight_format=args.weight_format,
        overwrite=args.overwrite,
    )
    load_format = "pt" if args.weight_format == "pt" else "safetensors"
    print(f"exported vLLM model to {args.output}")
    print(
        "serve with: "
        f"vllm serve {args.output} "
        f"--load-format {load_format} --tokenizer-mode slow"
    )


if __name__ == "__main__":
    main()
