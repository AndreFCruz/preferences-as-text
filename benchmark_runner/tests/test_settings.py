from types import SimpleNamespace

import pytest

from prefs_bench import cli, settings


def test_every_file_loads_and_fits_its_model():
    for model, name in {"zai-org--GLM-5.3-Flash": "glm-5.3-flash", "deepseek-ai/DeepSeek-V4-Flash-0731":
                        "deepseek-v4-flash", "Qwen/Qwen3.5-122B-A10B": "qwen3.5-122b",
                        "mistralai--NemoChonk-Flash-422B-A24B-Preview": "nemochonk-flash"}.items():
        assert settings.find_file(model).stem == name
    for path in settings.MODELS.glob("*.toml"):
        assert settings.load("some-model", str(path)).sampling["max_tokens"] > 0


def test_a_folder_of_the_hugging_face_cache_names_its_model():
    folder = "/cache/hub/models--zai-org--GLM-5.3-Flash/snapshots/0123abc"
    assert settings.model_name(folder) == "models--zai-org--GLM-5.3-Flash"
    assert settings.find_file(folder).stem == "glm-5.3-flash"


def test_unknown_model_uses_the_defaults():
    assert settings.find_file("/models/Some-New-Model") is None
    assert settings.load("/models/Some-New-Model").answer_after == "</think>"


def test_overrides_win():
    loaded = settings.load("mistral-small-4", overrides=["template.reasoning_effort=none", "sampling.max_tokens=99",
                                                         "answer_after=''"])
    assert loaded.template == {"reasoning_effort": "none"}
    assert loaded.sampling == {"temperature": 0.7, "max_tokens": 99}
    assert loaded.answer_after == ""


@pytest.mark.parametrize("text, value", [("false", False), ("False", False), ("high", "high"), ("it's", "it's"),
                                         ("3", 3)])
def test_override_values(text, value):
    assert settings.load("some-model", overrides=[f"template.x={text}"]).template["x"] == value


@pytest.mark.parametrize("override", ["answer_after", "sampling.max_tokens", "=3", "sampling. x=3", "sampling.=3",
                                      "answer_after=3", "template=high", "max_tokens=3"])
def test_malformed_overrides_are_refused(override):
    with pytest.raises(settings.InputError):
        settings.load("some-model", overrides=[override])


def test_remote_code_needs_the_flag(tmp_path, monkeypatch, capsys):
    """Neither a model's name nor --set may switch it on."""
    monkeypatch.setattr(cli, "Benchmark", lambda *_: SimpleNamespace(datasets=[]))
    run = ["run", "--data", "x", "--out", str(tmp_path), "--model"]
    for model in (["org/my-MiMo-V2.6-Flash"], ["m", "--set", "engine.trust_remote_code=true"]):
        with pytest.raises(SystemExit):
            cli.main([*run, *model])
        assert "--trust-remote-code" in capsys.readouterr().err
        cli.main([*run, *model, "--trust-remote-code"])


def test_mistakes_end_in_one_line(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(["preview", "--data", str(tmp_path)])
    assert "is not a copy of the benchmark" in capsys.readouterr().err
