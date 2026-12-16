from __future__ import annotations

import pytest

# NOTE: Stub modules (torch, litellm, sentence_transformers, transformers) are
# set up in conftest.py before any test imports occur during collection.

from llms_for_md import llm_utils


def test_resolve_model_name_or_path_prefers_api_model(monkeypatch) -> None:
    monkeypatch.setattr(llm_utils, "is_litellm_model", lambda *args, **kwargs: True)
    assert llm_utils.resolve_model_name_or_path("api-model") == "api-model"


def test_resolve_model_name_or_path_prefers_local_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(llm_utils, "is_litellm_model", lambda *args, **kwargs: False)
    model_name = "local/model"
    model_dir = tmp_path / "local--model"
    model_dir.mkdir()

    resolved = llm_utils.resolve_model_name_or_path(model_name, models_dir=tmp_path)
    assert resolved == model_dir.as_posix()

    with pytest.raises(FileNotFoundError):
        llm_utils.resolve_model_name_or_path("missing/model", models_dir=tmp_path)


def test_resolve_model_name_or_path_falls_back_to_hf_identifier(monkeypatch) -> None:
    monkeypatch.setattr(llm_utils, "is_litellm_model", lambda *args, **kwargs: False)
    assert llm_utils.resolve_model_name_or_path("hf-model") == "hf-model"


def test_cleanup_llm_response_strips_assistant_prefix() -> None:
    assert llm_utils.cleanup_llm_response(" Assistant:  result ") == "result"
    assert llm_utils.cleanup_llm_response("assistant value") == "value"
    assert llm_utils.cleanup_llm_response("assistant assistant echo") == "assistant echo"
