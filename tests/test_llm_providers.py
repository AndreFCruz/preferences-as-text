"""Tests for API provider routing (Bifrost AI Gateway)."""
import sys
import json
from unittest.mock import patch, MagicMock

import pytest

from llms_for_md import llm_providers
from llms_for_md.classifiers import LLMClassifier

from mock_objects import MockResponse


@pytest.fixture
def mock_openai(monkeypatch):
    """Stub the `openai` module (not installed in CI)."""
    openai_module = MagicMock(name="openai")
    monkeypatch.setitem(sys.modules, "openai", openai_module)
    return openai_module


@pytest.fixture
def bifrost_env(monkeypatch, mock_openai):
    monkeypatch.setenv("BIFROST_KEY", "fake-test-key")
    monkeypatch.setenv("BIFROST_API_BASE", "https://gateway.example/openai")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setattr(llm_providers, "SYSTEM_CA_BUNDLE_PATHS", ("/nonexistent/ca.crt",))
    monkeypatch.setattr(llm_providers, "register_model_info_if_unknown", MagicMock())
    return mock_openai


def test_to_litellm_model_name():
    assert llm_providers.to_litellm_model_name("bifrost/example-model") == "openai/example-model"
    assert llm_providers.to_litellm_model_name("azure/gpt-5") == "azure/gpt-5"
    assert llm_providers.to_litellm_model_name("openai/gpt-5") == "openai/gpt-5"


def test_provider_call_kwargs_non_bifrost_is_empty(monkeypatch):
    monkeypatch.delenv("BIFROST_KEY", raising=False)
    assert llm_providers.get_provider_call_kwargs("azure/gpt-5") == {}


def test_provider_call_kwargs_bifrost(bifrost_env):
    kwargs = llm_providers.get_provider_call_kwargs("bifrost/example-chat")

    # Only an OpenAI client is passed: the key must not be a LiteLLM call kwarg (logged at DEBUG)
    assert set(kwargs) == {"client"}
    assert kwargs["client"] is bifrost_env.OpenAI.return_value
    client_kwargs = bifrost_env.OpenAI.call_args.kwargs
    assert client_kwargs["base_url"] == "https://gateway.example/openai"
    assert client_kwargs["api_key"] == "fake-test-key"
    bifrost_env.DefaultHttpxClient.assert_called_once_with(verify=True)  # no CA bundle found


def test_provider_call_kwargs_bifrost_api_base_override(bifrost_env, monkeypatch):
    monkeypatch.setenv("BIFROST_API_BASE", "https://example.org/v1")
    llm_providers.get_provider_call_kwargs("bifrost/example-chat")
    assert bifrost_env.OpenAI.call_args.kwargs["base_url"] == "https://example.org/v1"


def test_provider_call_kwargs_bifrost_missing_api_base(bifrost_env, monkeypatch):
    monkeypatch.delenv("BIFROST_API_BASE", raising=False)
    with pytest.raises(RuntimeError, match="BIFROST_API_BASE"):
        llm_providers.get_provider_call_kwargs("bifrost/example-chat")
    bifrost_env.OpenAI.assert_not_called()


def test_provider_call_kwargs_bifrost_missing_key(monkeypatch):
    monkeypatch.delenv("BIFROST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="BIFROST_KEY"):
        llm_providers.get_provider_call_kwargs("bifrost/example-model")


def test_ca_bundle_from_system_store(monkeypatch, tmp_path):
    bundle = tmp_path / "ca.crt"
    bundle.write_text("")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setattr(llm_providers, "SYSTEM_CA_BUNDLE_PATHS", ("/nonexistent/ca.crt", str(bundle)))
    assert llm_providers.get_ca_bundle_path() == str(bundle)


def test_ca_bundle_from_env(monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", "/some/ca-bundle.crt")
    assert llm_providers.get_ca_bundle_path() == "/some/ca-bundle.crt"


def test_ca_bundle_used_for_ssl_verification(bifrost_env, monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", "/some/ca-bundle.crt")
    with patch.object(llm_providers.ssl, "create_default_context") as mock_ssl_context:
        llm_providers.get_provider_call_kwargs("bifrost/example-model")
    mock_ssl_context.assert_called_once_with(cafile="/some/ca-bundle.crt")
    bifrost_env.DefaultHttpxClient.assert_called_once_with(verify=mock_ssl_context.return_value)


@patch("llms_for_md.classifiers.llm_base.APIClient")
def test_classifier_routes_bifrost_without_leaking_key(mock_api_client_cls, bifrost_env):
    """Requests use the LiteLLM model name; the gateway client is bound to the call, not the request."""
    raw_api_call = MagicMock(name="litellm.completion")
    mock_api_client = MagicMock()
    mock_api_client.api_call = raw_api_call
    mock_api_client.make_requests_with_retries.return_value = [MockResponse("Answer: [[A]]")]
    mock_api_client_cls.return_value = mock_api_client

    classifier = LLMClassifier(
        model_name="bifrost/example-model",
        answer_regex=r"\[\[([AB])\]\]",
        system_prompt="Test prompt",
    )
    assert classifier.complete_prompt_responses(["prompt"])[0][0] == "A"

    # Request dicts (which end up in the saved history) carry no credentials
    requests = mock_api_client.make_requests_with_retries.call_args.kwargs["requests"]
    assert requests[0]["model"] == "openai/example-model"
    assert not {"api_key", "api_base", "client"} & set(requests[0])

    # The API call itself is bound to the gateway client
    mock_api_client.api_call(model="openai/example-model", messages=[])
    raw_api_call.assert_called_once_with(
        model="openai/example-model", messages=[], client=bifrost_env.OpenAI.return_value,
    )


@patch("llms_for_md.classifiers.llm_base.APIClient")
def test_classifier_non_bifrost_unchanged(mock_api_client_cls):
    raw_api_call = MagicMock(name="litellm.completion")
    mock_api_client = MagicMock()
    mock_api_client.api_call = raw_api_call
    mock_api_client.make_requests_with_retries.return_value = [MockResponse("Answer: [[B]]")]
    mock_api_client_cls.return_value = mock_api_client

    classifier = LLMClassifier(model_name="azure/gpt-5", answer_regex=r"\[\[([AB])\]\]", system_prompt="p")
    classifier.complete_prompt_responses(["prompt"])

    requests = mock_api_client.make_requests_with_retries.call_args.kwargs["requests"]
    assert requests[0]["model"] == "azure/gpt-5"
    assert mock_api_client.api_call is raw_api_call


def test_real_api_client_routes_bifrost_without_leaking_key(bifrost_env, monkeypatch):
    """End-to-end through the real `llm_api_client.APIClient` (only LiteLLM's network calls are faked).

    Guards against `llm_api_client` upgrades that bypass `APIClient.api_call`, which
    would silently drop the bound gateway client.
    """
    api_client_module = pytest.importorskip("llm_api_client.api_client")
    litellm = api_client_module.litellm

    received_calls = []

    def fake_completion(**kwargs):
        received_calls.append(kwargs)
        return MockResponse("Answer: [[B]]", model="example-model")

    monkeypatch.setattr(litellm, "completion", fake_completion, raising=False)
    monkeypatch.setattr(litellm, "get_supported_openai_params", lambda **_: ["temperature", "seed"], raising=False)
    monkeypatch.setattr(litellm, "get_model_info", lambda *_, **__: {"max_input_tokens": 100_000}, raising=False)
    monkeypatch.setattr(litellm, "token_counter", lambda **_: 10, raising=False)
    monkeypatch.setattr("llms_for_md.classifiers.llm_base.APIClient", api_client_module.APIClient)

    classifier = LLMClassifier(
        model_name="bifrost/example-model",
        answer_regex=r"\[\[([AB])\]\]",
        system_prompt="Test prompt",
    )
    assert classifier.complete_prompt_responses(["prompt"])[0][0] == "B"

    assert len(received_calls) == 1
    assert received_calls[0]["model"] == "openai/example-model"
    assert received_calls[0]["client"] is bifrost_env.OpenAI.return_value
    assert "api_key" not in received_calls[0]

    history = classifier.history
    assert len(history) == 1
    assert "fake-test-key" not in json.dumps(history, default=str)


@pytest.fixture
def mock_litellm(monkeypatch):
    litellm_module = MagicMock(name="litellm")
    monkeypatch.setitem(sys.modules, "litellm", litellm_module)
    return litellm_module


def _gateway_model(model_id, **info):
    model = MagicMock()
    model.id = model_id
    model.model_extra = info
    return model


def test_register_model_info_skipped_if_known(mock_litellm):
    client = MagicMock()
    llm_providers.register_model_info_if_unknown(client, "bifrost/example-chat")
    mock_litellm.get_model_info.assert_called_once_with("openai/example-chat")
    mock_litellm.register_model.assert_not_called()
    client.with_options.assert_not_called()


def test_register_model_info_from_gateway(mock_litellm):
    mock_litellm.get_model_info.side_effect = Exception("This model isn't mapped yet")
    client = MagicMock()
    client.base_url = "https://bifrost.example/openai/"
    client.with_options.return_value.models.list.return_value = [
        _gateway_model("azure/other-model", max_input_tokens=1, max_output_tokens=1, pricing={}),
        _gateway_model(
            "azure/example-chat", max_input_tokens=10000, max_output_tokens=1000,
            pricing={"prompt": "0.0000020000", "completion": "0.0000100000", "input_cache_read": "0.0000002000"}),
    ]

    llm_providers.register_model_info_if_unknown(client, "bifrost/example-chat")

    client.with_options.assert_called_once_with(base_url="https://bifrost.example/v1")
    mock_litellm.register_model.assert_called_once_with({
        "openai/example-chat": {
            "litellm_provider": "openai",
            "mode": "chat",
            "max_input_tokens": 10000,
            "max_output_tokens": 1000,
            "input_cost_per_token": 2e-06,
            "output_cost_per_token": 1e-05,
            "cache_read_input_token_cost": 2e-07,
        },
    })


def test_register_model_info_failure_only_warns(mock_litellm, caplog):
    mock_litellm.get_model_info.side_effect = Exception("This model isn't mapped yet")
    client = MagicMock()
    client.base_url = "https://bifrost.example/openai"
    client.with_options.return_value.models.list.return_value = []   # model not listed

    llm_providers.register_model_info_if_unknown(client, "bifrost/example-model")

    mock_litellm.register_model.assert_not_called()
    assert "cost tracking will report $0" in caplog.text
