"""Tests for API provider routing (Bifrost AI Gateway). The wiring into the package's API backend is tested in
test_experiments.py (test_run_llm_default_backend_wires_the_gateway)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from textprefbench.errors import InputError, RunStopped
from textprefbench.llm import settings
from textprefbench.llm.backends import Request

from paper_tooling import experiments, llm_providers


@pytest.fixture
def bifrost_env(monkeypatch):
    monkeypatch.setenv("BIFROST_KEY", "fake-test-key")
    monkeypatch.setenv("BIFROST_API_BASE", "https://gateway.example/openai")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setattr(llm_providers, "SYSTEM_CA_BUNDLE_PATHS", ("/nonexistent/ca.crt",))


def set_env(monkeypatch, env: dict) -> None:
    """Set the variables of `env`; None unsets one."""
    for name, value in env.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


@pytest.mark.parametrize("model, expected", [("bifrost/example-model", "openai/example-model"),
                                             ("azure/gpt-5", "azure/gpt-5"), ("openai/gpt-5", "openai/gpt-5")])
def test_to_litellm_model_name(model, expected):
    assert llm_providers.to_litellm_model_name(model) == expected


# The name of the key's variable, not the key: the backend reads it and makes the client that sends requests.
@pytest.mark.parametrize("model, env, expected", [
    pytest.param("azure/gpt-5", {"BIFROST_KEY": None}, {}, id="non_bifrost_is_empty"),
    pytest.param("bifrost/example-chat", {},
                 {"base_url": "https://gateway.example/openai", "api_key_env": "BIFROST_KEY", "ca_bundle": None},
                 id="bifrost"),
    pytest.param("bifrost/example-chat", {"BIFROST_API_BASE": "https://example.org/v1"},
                 {"base_url": "https://example.org/v1", "api_key_env": "BIFROST_KEY", "ca_bundle": None},
                 id="bifrost_api_base_override"),
])
def test_backend_options(bifrost_env, monkeypatch, model, env, expected):
    set_env(monkeypatch, env)
    assert llm_providers.get_backend_options(model) == expected


@pytest.mark.parametrize("missing", ["BIFROST_API_BASE", "BIFROST_KEY"])
def test_backend_options_bifrost_missing_variable(bifrost_env, monkeypatch, missing):
    monkeypatch.delenv(missing)
    with pytest.raises(InputError, match=missing):
        llm_providers.get_backend_options("bifrost/example-chat")


@pytest.mark.parametrize("ssl_cert_file", [None, "/some/ca-bundle.crt"], ids=["system_store", "env"])
def test_ca_bundle(monkeypatch, tmp_path, ssl_cert_file):
    """SSL_CERT_FILE, else the first system store path that exists."""
    bundle = tmp_path / "ca.crt"
    bundle.write_text("")
    set_env(monkeypatch, {"SSL_CERT_FILE": ssl_cert_file})
    monkeypatch.setattr(llm_providers, "SYSTEM_CA_BUNDLE_PATHS", ("/nonexistent/ca.crt", str(bundle)))
    assert llm_providers.get_ca_bundle_path() == (ssl_cert_file or str(bundle))


def test_ca_bundle_is_given_to_the_backend(bifrost_env, monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", "/some/ca-bundle.crt")
    assert llm_providers.get_backend_options("bifrost/example-model")["ca_bundle"] == "/some/ca-bundle.crt"


@pytest.mark.parametrize("api_base", ["http://gateway.example/openai", "https://gateway.example/openai?mark=X"])
def test_an_unsafe_gateway_is_refused_by_its_variable(bifrost_env, monkeypatch, api_base):
    monkeypatch.setenv("BIFROST_API_BASE", api_base)
    with pytest.raises(InputError, match=r"^\$BIFROST_API_BASE: "):
        experiments.api_backend("bifrost/example", settings.load("bifrost/example", "api"), max_rpm=10,
                                max_tpm=10_000, workers=1, timeout_s=2, max_requests=1)


def test_a_gateway_request(monkeypatch):
    """The real client against a local gateway: the path, the model name and the gateway's key; a wrong key stops."""
    pytest.importorskip("llm_api_client")
    posts = []

    class Gateway(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            posts.append((self.path, body["model"], self.headers["Authorization"]))
            data = json.dumps({"error": {"message": "unknown virtual key"}}).encode()
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("BIFROST_KEY", "fake-test-key")
    monkeypatch.setenv("BIFROST_API_BASE", f"http://127.0.0.1:{server.server_address[1]}/openai")
    try:
        backend = experiments.api_backend("bifrost/example-chat", settings.load("openai/example-chat", "api"),
                                          workers=1, max_rpm=500, max_tpm=2_000_000, timeout_s=5, max_requests=None)
        backend.start()
        backend.submit([Request(("u", "i"), [{"role": "user", "content": "x"}], 1)])
        with pytest.raises(RunStopped, match=r"^HTTP 401: unknown virtual key: check \$BIFROST_API_BASE, --model and "
                                             r"\$BIFROST_KEY; rerun to resume$"):
            backend.poll()
        backend.close()
    finally:
        server.shutdown()
        server.server_close()
    assert posts == [("/openai/chat/completions", "example-chat", "Bearer fake-test-key")]
