"""``--verifier-name-or-path`` precedence when training ``--from-pretrained``.

Fine-tuning an existing draft against a different verifier (e.g. a quantized
deployment target) must load verifier-owned weights from the CLI verifier and
record it in the new checkpoint, not silently keep the verifier saved in the
draft config. See issue #1338.
"""

import argparse
import logging
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from speculators.models.eagle3 import Eagle3DraftModel
from speculators.train.cli import (
    _build_from_config_only,
    build_draft_model,
    resolve_verifier_name_or_path,
)
from tests.unit.train.test_draft_config_init import (
    TINY_LLAMA_KWARGS,
    _make_eagle3_config,
    _save_config_only_dir,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _save_tiny_verifier(path: Path, fill: float) -> Path:
    """Save a tiny Llama verifier whose final norm and lm_head are all ``fill``,
    so tests can tell which verifier a draft's weights came from."""
    torch.manual_seed(0)
    # 8 layers so the default Eagle3 target layer ids ([2, 4, 5]) are valid.
    verifier = LlamaForCausalLM(
        LlamaConfig(**{**TINY_LLAMA_KWARGS, "num_hidden_layers": 8})
    )
    with torch.no_grad():
        verifier.model.norm.weight.fill_(fill)
        verifier.lm_head.weight.fill_(fill)
    verifier.save_pretrained(str(path), safe_serialization=True)
    return path


def _args(from_pretrained: Path, verifier_name_or_path: str) -> argparse.Namespace:
    return argparse.Namespace(
        from_pretrained=str(from_pretrained),
        verifier_name_or_path=verifier_name_or_path,
        draft_attn_impl="eager",
    )


@pytest.fixture
def verifiers(tmp_path):
    """Two local verifiers with distinguishable weights: original and new."""
    original = _save_tiny_verifier(tmp_path / "original_verifier", fill=1.0)
    new = _save_tiny_verifier(tmp_path / "new_verifier", fill=2.0)
    return str(original), str(new)


def _assert_weights_from(model: Eagle3DraftModel, fill: float) -> None:
    assert torch.all(model.verifier_norm.weight == fill)
    assert torch.all(model.verifier_lm_head.weight == fill)


# ---------------------------------------------------------------------------
# resolve_verifier_name_or_path
# ---------------------------------------------------------------------------


def test_resolve_cli_overrides_saved_verifier_and_warns(caplog):
    config = _make_eagle3_config("saved-verifier")

    with caplog.at_level(logging.WARNING, logger="speculators.train.cli"):
        resolved = resolve_verifier_name_or_path(config, "cli-verifier")

    assert resolved == "cli-verifier"
    assert config.speculators_config.verifier.name_or_path == "cli-verifier"
    assert "cli-verifier" in caplog.text
    assert "saved-verifier" in caplog.text


def test_resolve_same_verifier_does_not_warn(caplog):
    config = _make_eagle3_config("same-verifier")

    with caplog.at_level(logging.WARNING, logger="speculators.train.cli"):
        resolved = resolve_verifier_name_or_path(config, "same-verifier")

    assert resolved == "same-verifier"
    assert not caplog.records


@pytest.mark.parametrize("cli_value", [None, ""])
def test_resolve_falls_back_to_saved_verifier(cli_value):
    config = _make_eagle3_config("saved-verifier")

    assert resolve_verifier_name_or_path(config, cli_value) == "saved-verifier"
    assert config.speculators_config.verifier.name_or_path == "saved-verifier"


@pytest.mark.parametrize("saved", [None, ""])
def test_resolve_fills_empty_saved_verifier(saved):
    config = _make_eagle3_config(saved)

    assert resolve_verifier_name_or_path(config, "cli-verifier") == "cli-verifier"
    assert config.speculators_config.verifier.name_or_path == "cli-verifier"


@pytest.mark.parametrize("saved", [None, ""])
def test_resolve_raises_without_any_verifier(saved):
    config = _make_eagle3_config(saved)

    with pytest.raises(ValueError, match="No verifier supplied"):
        resolve_verifier_name_or_path(config, None)


# ---------------------------------------------------------------------------
# Config-only --from-pretrained: verifier weights come from the CLI verifier
# ---------------------------------------------------------------------------


def test_config_only_loads_verifier_weights_from_cli_verifier(tmp_path, verifiers):
    original, new = verifiers
    model_dir = _save_config_only_dir(tmp_path, verifier_name_or_path=original)

    model = _build_from_config_only(
        Eagle3DraftModel,
        str(model_dir),
        None,
        None,
        verifier_name_or_path=new,
        draft_attn_impl="eager",
    )

    assert model.config.speculators_config.verifier.name_or_path == new
    _assert_weights_from(model, fill=2.0)


# ---------------------------------------------------------------------------
# Checkpoint --from-pretrained: trained draft weights kept, verifier replaced
# ---------------------------------------------------------------------------


def _save_trained_checkpoint(tmp_path: Path, verifier: str) -> Path:
    """Save a full draft checkpoint whose trainable ``fc`` weights are a known
    value, standing in for a trained draft."""
    model = Eagle3DraftModel(_make_eagle3_config(verifier))
    with torch.no_grad():
        model.fc.weight.fill_(0.5)
    model_dir = tmp_path / "trained_draft"
    model.save_pretrained(str(model_dir))
    return model_dir


def test_checkpoint_uses_cli_verifier_and_keeps_draft_weights(tmp_path, verifiers):
    original, new = verifiers
    model_dir = _save_trained_checkpoint(tmp_path, original)

    model = build_draft_model(_args(model_dir, new), Eagle3DraftModel, None, None, None)

    assert torch.all(model.fc.weight == 0.5), "trained draft weights were lost"
    assert model.config.speculators_config.verifier.name_or_path == new
    _assert_weights_from(model, fill=2.0)


def test_checkpoint_records_cli_verifier_when_resaved(tmp_path, verifiers):
    """The new checkpoint names the CLI verifier, so ``vllm serve`` pairs the
    fine-tuned draft with the verifier it was trained against."""
    original, new = verifiers
    model_dir = _save_trained_checkpoint(tmp_path, original)
    model = build_draft_model(_args(model_dir, new), Eagle3DraftModel, None, None, None)

    resaved = tmp_path / "finetuned_draft"
    model.save_pretrained(str(resaved))

    config = Eagle3DraftModel.config_class.from_pretrained(str(resaved))
    assert config.speculators_config.verifier.name_or_path == new


def test_checkpoint_same_verifier_is_unchanged(tmp_path, verifiers):
    original, _ = verifiers
    model_dir = _save_trained_checkpoint(tmp_path, original)

    model = build_draft_model(
        _args(model_dir, original), Eagle3DraftModel, None, None, None
    )

    assert model.config.speculators_config.verifier.name_or_path == original
    _assert_weights_from(model, fill=1.0)
