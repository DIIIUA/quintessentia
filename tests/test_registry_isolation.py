"""Importing optional acceleration cannot change the native architecture graph."""
import pytest
import torch
from accelerate import init_empty_weights
from transformers import LlamaConfig
from src import quintessentia_integrated as module


@pytest.mark.parametrize('foreign_config', [False, True])
def test_external_auto_registration_is_normalized_before_device_execution(monkeypatch, foreign_config):
    config_type = type('ForeignLlamaConfig', (LlamaConfig,), {'__module__': 'fla.fake'}) if foreign_config else LlamaConfig
    cfg = config_type(hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=32)
    foreign = type('ForeignRegisteredLM', (torch.nn.Module,), {'__module__': 'fla.fake'})()
    monkeypatch.setattr(module.AutoModelForCausalLM, 'from_config', lambda *a, **k: foreign)
    with init_empty_weights():
        config, model = module._build_runtime_model(cfg, torch.bfloat16)
    assert type(config).__module__.startswith('transformers.models.llama.')
    assert type(model).__module__.startswith('transformers.models.llama.')
    assert model.config is config
    assert model.get_input_embeddings().weight.device.type == 'meta'
    assert model.get_input_embeddings().weight.dtype == torch.bfloat16
