from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from cs336.export_vllm import export_checkpoint_to_vllm
from cs336.model import (
    RotaryPositionalEmbedding,
    TransformerConfig,
    TransformerLM,
)
from cs336.optimizer import Muon
from cs336.tokenizer import save_bpe
from cs336.train import TrainingConfig, save_checkpoint


def _create_checkpoint(tmp_path: Path) -> tuple[Path, Path, Path, TransformerLM]:
    vocab_path = tmp_path / "vocab.json"
    merges_path = tmp_path / "merges.txt"
    checkpoint_path = tmp_path / "checkpoint.pt"
    vocab = {token_id: bytes([token_id]) for token_id in range(256)}
    vocab[256] = b"<|endoftext|>"
    save_bpe(vocab, [], vocab_path, merges_path)

    model = TransformerLM(
        TransformerConfig(
            vocab_size=len(vocab),
            context_length=8,
            d_model=16,
            num_layers=2,
            num_heads=4,
            d_ff=32,
            dropout=0.0,
        )
    )
    optimizer = Muon(model.parameters(), lr=1e-3)
    save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        step=3,
        training_config=TrainingConfig(
            context_length=8,
            batch_size=1,
            max_steps=3,
            warmup_steps=0,
            eval_batches=1,
            log_interval=1,
        ),
    )
    return checkpoint_path, vocab_path, merges_path, model


def test_reordered_adjacent_rope_matches_llama_rope() -> None:
    head_dim = 8
    sequence_length = 5
    rope = RotaryPositionalEmbedding(
        head_dim=head_dim,
        context_length=16,
    )
    x = torch.randn(1, 1, sequence_length, head_dim)
    permutation = torch.cat(
        (
            torch.arange(0, head_dim, 2),
            torch.arange(1, head_dim, 2),
        )
    )

    actual = rope(x)[..., permutation]
    reordered = x[..., permutation]
    cos_half = rope.cos[:sequence_length][None, None]
    sin_half = rope.sin[:sequence_length][None, None]
    cos = torch.cat((cos_half, cos_half), dim=-1)
    sin = torch.cat((sin_half, sin_half), dim=-1)
    half = head_dim // 2
    rotate_half = torch.cat(
        (-reordered[..., half:], reordered[..., :half]),
        dim=-1,
    )
    expected = reordered * cos + rotate_half * sin

    torch.testing.assert_close(actual, expected)


def test_export_checkpoint_to_vllm_llama_directory(tmp_path: Path) -> None:
    checkpoint_path, vocab_path, merges_path, model = _create_checkpoint(
        tmp_path
    )
    output_path = tmp_path / "vllm-model"

    result = export_checkpoint_to_vllm(
        checkpoint_path,
        output_path,
        vocab_path=vocab_path,
        merges_path=merges_path,
    )

    assert result == output_path
    expected_files = {
        "config.json",
        "export_metadata.json",
        "generation_config.json",
        "merges.txt",
        "pytorch_model.bin",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "vocab.json",
    }
    assert {path.name for path in output_path.iterdir()} == expected_files

    config = json.loads((output_path / "config.json").read_text())
    assert config["architectures"] == ["LlamaForCausalLM"]
    assert config["vocab_size"] == model.config.vocab_size
    assert config["eos_token_id"] == 256
    assert config["tie_word_embeddings"] is True

    exported = torch.load(
        output_path / "pytorch_model.bin",
        weights_only=True,
    )
    assert "model.embed_tokens.weight" in exported
    assert "model.layers.0.self_attn.q_proj.weight" in exported
    assert "model.layers.1.mlp.down_proj.weight" in exported
    assert "lm_head.weight" not in exported

    source = model.state_dict()
    fused_qkv = source["layers.0.attention.qkv_projection.weight"]
    query, key, _ = fused_qkv.chunk(3, dim=0)
    permutation = torch.tensor([0, 2, 1, 3])
    expected_query = (
        query.reshape(4, 4, 16)[:, permutation, :].reshape_as(query)
    )
    expected_key = (
        key.reshape(4, 4, 16)[:, permutation, :].reshape_as(key)
    )
    torch.testing.assert_close(
        exported["model.layers.0.self_attn.q_proj.weight"],
        expected_query,
    )
    torch.testing.assert_close(
        exported["model.layers.0.self_attn.k_proj.weight"],
        expected_key,
    )

    with pytest.raises(FileExistsError, match="not empty"):
        export_checkpoint_to_vllm(
            checkpoint_path,
            output_path,
            vocab_path=vocab_path,
            merges_path=merges_path,
        )
