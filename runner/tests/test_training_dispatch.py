"""Exercise the complete runner handoff without downloading a production model."""
import dataclasses
import json
import sys
from types import SimpleNamespace

import pytest

from sytra_runner.backends import unsloth_sft as backend
from sytra_runner.config import RunConfig
from sytra_runner.performance.hardware import HardwareProfile
from test_performance import adapter, config_raw


@pytest.mark.parametrize("resume", [False, True])
def test_source_is_loaded_without_reinitialization_and_resume_is_forwarded(tmp_path, monkeypatch, resume):
    source = adapter(tmp_path)
    raw = config_raw(tmp_path)
    raw["data"]["jsonl_path"] = str(tmp_path / "data.jsonl")
    (tmp_path / "data.jsonl").write_text('{"prompt":"hi","completion":"hello"}\n')
    raw["train"].update(max_steps=500, packing=False)
    raw["adapter"]["quant_bits"] = 4
    if resume:
        raw["output"]["resume_from_checkpoint"] = str(source)
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
            (source / name).write_bytes(b"state")
        (source / "trainer_state.json").write_text('{"global_step": 400}')
    else:
        raw["init_adapter"] = str(source)
    calls = {}

    class Model:
        peft_config = {"default": object()}
        is_loaded_in_4bit = True
        config = SimpleNamespace(to_dict=lambda: {}, _attn_implementation="sdpa")

        def parameters(self):
            return [SimpleNamespace(requires_grad=True, numel=lambda: 16)]

        def save_pretrained(self, path):
            calls["saved"] = path

    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return [1, 2, 3]

        def save_pretrained(self, path):
            pass

    class Loader:
        @staticmethod
        def from_pretrained(**kwargs):
            calls["load"] = kwargs
            return Model(), Tokenizer()

        @staticmethod
        def for_training(model, **kwargs):
            calls["for_training"] = kwargs

        @staticmethod
        def get_peft_model(*args, **kwargs):
            pytest.fail("Existing adapter must never be reinitialized")

    class Dataset(list):
        column_names = ["messages"]

        def map(self, function, **kwargs):
            assert kwargs["remove_columns"] == ["messages"]
            return Dataset(function(row) for row in self)

        def select(self, indices):
            return Dataset(self[index] for index in indices)

    fields = ["completion_only_loss", "packing", "per_device_train_batch_size", "gradient_accumulation_steps", "max_steps"]
    config_type = dataclasses.make_dataclass("SFTConfig", [(name, object, dataclasses.field(default=None)) for name in fields])

    class Trainer:
        def __init__(self, model, train_dataset, args, callbacks, processing_class):
            calls["args"] = args
            self.state = SimpleNamespace(global_step=500, log_history=[{"loss": .25}])

        def training_step(self, model, inputs):
            return 0

        def train(self, **kwargs):
            calls["train"] = kwargs

    fake_cuda = SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None,
                               reset_peak_memory_stats=lambda: None, is_bf16_supported=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda, version=SimpleNamespace(cuda="test")))
    monkeypatch.setitem(sys.modules, "unsloth", SimpleNamespace(FastLanguageModel=Loader))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(TrainerCallback=object, TrainingArguments=object))
    monkeypatch.setitem(sys.modules, "trl", SimpleNamespace(SFTConfig=config_type, SFTTrainer=Trainer))
    dataset = Dataset([{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}])
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *args, **kwargs: dataset))
    monkeypatch.setattr(backend, "detect_hardware", lambda *args: HardwareProfile(vram_total_gb=8))
    monkeypatch.setattr(backend, "apply_cpu_threads", lambda *args: None)
    assert backend.run_real_training(RunConfig.from_dict(raw)) == 0
    assert calls["load"]["model_name"] == str(source.resolve())
    assert calls["train"]["resume_from_checkpoint"] == (str(source.resolve()) if resume else None)
    assert calls["args"].completion_only_loss is True
    provenance = json.loads((tmp_path / "new-run/sytra-provenance.json").read_text())
    assert provenance["adapter_source"]["r"] == 32
