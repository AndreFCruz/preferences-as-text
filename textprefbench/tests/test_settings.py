"""Model settings files, --set overrides and the run description (ported from the vLLM runner prefs-bench)."""
import pytest

from textprefbench.errors import InputError
from textprefbench.llm import runner, settings, vllm

NON_FINITE = ["nan", "inf", "-inf", "+nan", "[1.0, nan]"]


@pytest.mark.parametrize("model, backend, stem", [
    ("zai-org--GLM-5.3-Flash", "vllm", "glm-5.3-flash"),
    ("deepseek-ai/DeepSeek-V4-Flash-0731", "vllm", "deepseek-v4-flash"),
    ("Qwen/Qwen3.5-122B-A10B", "vllm", "qwen3.5-122b"),
    ("mistralai--NemoChonk-Flash-422B-A24B-Preview", "vllm", "nemochonk-flash"),
    ("/cache/hub/models--zai-org--GLM-5.3-Flash/snapshots/0123abc", "vllm", "glm-5.3-flash"),  # the cache's folder
    ("/models/Some-New-Model", "vllm", None), ("Qwen/Qwen3.5-122B-A10B", "api", None)])
def test_the_file_of_a_model(model, backend, stem):
    found = settings.find_file(model, backend)
    assert (found and found.stem) == stem


def test_a_cache_folder_names_its_model_and_an_unknown_model_gets_the_defaults():
    assert settings.model_name("/cache/hub/models--zai-org--GLM-5.3-Flash/snapshots/0123abc") == (
        "models--zai-org--GLM-5.3-Flash")
    assert settings.load("/models/Some-New-Model", "vllm").answer_after == "</think>"


def test_every_file_loads():
    files = sorted(settings.MODELS.glob("*.toml"))
    assert len(files) >= 21 and files[0].parent.name == "models"
    for path in files:
        assert settings.load("some-model", "vllm", str(path)).sampling["max_tokens"] > 0
    for path in sorted((settings.MODELS / "api").glob("*.toml")):
        assert settings.load("some-model", "api", str(path)).request["temperature"] == 1.0


def test_overrides_win():
    loaded = settings.load("mistral-small-4", "vllm", overrides=["template.reasoning_effort=none",
                                                                 "sampling.max_tokens=99", "answer_after=''"])
    assert loaded.template == {"reasoning_effort": "none"}
    assert loaded.sampling == {"temperature": 0.7, "max_tokens": 99}
    assert loaded.answer_after == ""


def test_nested_tables_merge_key_by_key(tmp_path):
    """A nested key, from --set or a later file, replaces only itself: the other values of the package's nested
    tables (workarounds that keep vLLM from crashing or garbling text) stay. Lists and other values replace."""
    ergo = settings.load("org/Ergo", "vllm", overrides=["engine.attention_config.backend=FLASHINFER"])
    assert ergo.engine["attention_config"] == {"use_trtllm_attention": False, "backend": "FLASHINFER"}
    muse = settings.load("org/Muse-Spark-Open-NVFP4", "vllm",
                         overrides=["engine.hf_overrides.text_config.rope_theta=1000000"])
    assert muse.engine["hf_overrides"]["text_config"] == {"muse_spark_tep_fused_attn_all_reduce": False,
                                                          "rope_theta": 1000000}
    mimo = settings.load("org/MiMo-V2.6-Flash", "vllm", overrides=["engine.compilation_config.cudagraph_mode=NONE"])
    assert mimo.engine["compilation_config"] == {"custom_ops": ["+rotary_embedding"], "cudagraph_mode": "NONE"}
    replaced = settings.load("org/MiMo-V2.6-Flash", "vllm", overrides=["engine.compilation_config.custom_ops=[]"])
    assert replaced.engine["compilation_config"] == {"custom_ops": []}
    assert settings.load("org/MiMo-V2.6-Flash", "vllm").engine["compilation_config"] == {
        "custom_ops": ["+rotary_embedding"]}  # the merges changed no file's parsed values
    path = tmp_path / "mine.toml"
    path.write_text("[engine.attention_config]\nbackend = 'TRITON_ATTN'\n[profile.engine.attention_config]\n"
                    "x = 1\n")
    loaded = settings.load("m", "vllm", path, ["engine.attention_config.y=2"], task="profile")
    assert loaded.engine["attention_config"] == {"backend": "TRITON_ATTN", "x": 1, "y": 2}


@pytest.mark.parametrize("text, value", [("false", False), ("False", False), ("high", "high"), ("it's", "it's"),
                                         ("3", 3)])
def test_override_values(text, value):
    assert settings.load("some-model", "vllm", overrides=[f"template.x={text}"]).template["x"] == value


def test_an_empty_table_given_with_set():
    loaded = settings.load("openai/m", "api", overrides=["request.extra_body={}", "request.metadata.tags={}"])
    assert loaded.request["extra_body"] == {} and loaded.request["metadata"] == {"tags": {}}
    assert settings.load("m", "vllm", overrides=["engine.x={a={}}"]).engine["x"] == {"a": {}}


@pytest.mark.parametrize("text", ["2026-12-23", "2026-12-23T10:00:00Z", "10:00:00"])
def test_a_date_given_with_set_stays_text(text):
    """A TOML date is a value run.json cannot store: an override keeps it as typed, as the Muse files set it."""
    loaded = settings.load("org/muse-spark-open", "vllm", overrides=[f"template.current_date={text}"])
    assert loaded.template["current_date"] == text
    assert loaded.template == settings.load("org/muse-spark-open", "vllm",
                                            overrides=[f'template.current_date="{text}"']).template
    with pytest.raises(InputError, match=r"--set template\.x: run.json cannot store a value .*: quote dates"):
        settings.load("m", "vllm", overrides=["template.x=[2026-12-23]"])


def test_subclasses_of_plain_values_are_checked_and_sent_as_their_values():
    """Values and keys given from Python as enums of text or numbers, or NumPy numbers, are checked and sent as what
    JSON writes for them, not as an enum's name, at any level."""
    import enum

    import numpy as np

    class Field(str, enum.Enum):
        KEY = "api_key"
        HEADERS = "headers"
        EFFORT = "reasoning_effort"
        HIGH = "high"

    class Tokens(enum.IntEnum):
        MANY = 4096

    for request in ({Field.KEY: "x"}, {"extra_body": {Field.KEY: "x"}},
                    {"extra_body": {"routes": [{"name": "r", Field.HEADERS: {"a": "b"}}]}}):
        options = settings.load("openai/m", "api")
        options.update({"request": request})
        with pytest.raises(InputError, match="hold no credential"):
            settings.checked(options, "api")
    options = settings.load("openai/m", "api")
    options.update({"request": {Field.EFFORT: Field.HIGH, "max_completion_tokens": Tokens.MANY,
                                "temperature": np.float64(0.5), "extra_body": {Field.EFFORT: "low"}}})
    sent = settings.checked(options, "api").request
    assert {key: (value, type(value)) for key, value in sent.items() if key != "extra_body"} == {
        "reasoning_effort": ("high", str), "max_completion_tokens": (4096, int), "temperature": (0.5, float)}
    assert sent["extra_body"] == {"reasoning_effort": "low"}
    assert all(type(key) is str for key in [*sent, *sent["extra_body"]])


OVERRIDES = [
    # credentials at any level, also as headers of any name, and inside lists
    *((f"request.{field}", f"request.{name}: settings are saved in run.json.*--api-key-env" if name else "credential")
      for field, name in [
          ("api_key=sk-x", "api_key"), ("api-key=k", "api-key"), ("client_secret=s", "client_secret"),
          ("Ocp-Apim-Subscription-Key=k", "Ocp-Apim-Subscription-Key"), ("x-auth-token=t", "x-auth-token"),
          ("extra_headers={Authorization='Bearer x'}", None), ("extra_body={x_api_key='k'}", "extra_body.x_api_key"),
          ("extra_body={routes=[{headers={X-Auth='MARKER'}}]}", "extra_body.routes.0.headers"),
          ("extra_body={a=[[{password='MARKER'}]]}", "extra_body.a.0.0.password")]),
    # fields that the backend sets, or with which LiteLLM would resend, answer or reroute a request
    *((f"{section}.{field}", f"{section}.{field.partition('=')[0]}: not a request setting")
      for section in ("request", "retry_request") for field in [
          "model=x", "messages=[]", "stream=true", "timeout=5", "client='x'", "call=1", "base_url='http://h'",
          "api_version='2024-01-01'", "deployment_id='other'", "custom_llm_provider='azure'", "azure=true",
          "mock_response='[[9]]'", "mock_timeout=true", "max_retries=3", "num_retries=1", "retry_policy={}",
          "fallbacks=[{model='x',api_key='MARKER'}]", "context_window_fallbacks=[]", "model_list=[]"]),
    ("request.extra_body={messages=[{role='user',content='x'}]}", "request.messages: not a request setting"),
    ("retry_request.extra_body={model='other'}", "retry_request.model: not a request setting"),
]
# the engine options go into every session of run.json and into the run's identity: no token there
VLLM_OVERRIDES = [
    ("engine.hf_token=hf_SECRET", "engine.hf_token: settings are saved in run.json.*HF_TOKEN"),
    ("engine.hf_overrides={api_key='k'}", "engine.hf_overrides.api_key: "),
    ("template.token=t", "template.token: "),
    ("engine.hf_overrides={x=[{api_key='k'}]}", "engine.hf_overrides.x.0.api_key: "),
    ("sampling.skip_special_tokens=true", "sampling.skip_special_tokens: the vllm backend keeps special tokens"),
]


@pytest.mark.parametrize("model, backend, override, message", [
    # run.json and leaderboard rows keep the request settings: an endpoint or key there would be published, and a
    # model or messages field would replace the request's own
    *(("openai/gpt-6-luna", "api", override, message) for override, message in OVERRIDES),
    *(("Qwen/Qwen3-0.6B", "vllm", override, message) for override, message in VLLM_OVERRIDES),
    ("m", "vllm", "request.seed=1", "request applies to the api backend only"),
    ("m", "vllm", "retry_request.max_completion_tokens=9", "retry_request applies to the api backend only"),
    ("m", "api", "sampling.max_tokens=9", "sampling applies to the vllm backend only"),
    ("m", "stub", "engine.max_model_len=9", "engine applies to the vllm backend only"),
    *(("some-model", "vllm", override, None) for override in [
        "answer_after", "sampling.max_tokens", "=3", "sampling. x=3", "sampling.=3", "answer_after=3",
        "template=high", "max_tokens=3"]),
    # a diagnostic names the keys, never the values or the text of an override: one of them may be a credential
    *(("openai/m", "api", override, None) for override in [
        'request.metadata=[{api_key="MARKER",date=2026-12-24}]', 'request.metadata={token="MARKER",x=nan}', "MARKER",
        "bad key=MARKER", "request.x MARKER"]),
    ("m", "vllm", "engines.x=1", "unknown setting"),
    ("m", "gpu", None, "unknown backend"),
    # nan never equals itself, so a run would never match its own run.json
    *(("m", "api", f"request.temperature={value}", r"--set request\.temperature: run.json cannot store a value .*"
       "use finite numbers") for value in NON_FINITE),
])
def test_overrides_are_refused(model, backend, override, message):
    """In one line, naming no value."""
    with pytest.raises(InputError, match=message) as raised:
        settings.load(model, backend, overrides=[override] if override else [])
    assert "\n" not in str(raised.value) and "MARKER" not in str(raised.value)


@pytest.mark.parametrize("text, message, tasks", [
    ("[template]\ncurrent_date = 2026-12-23\n",
     r"mine\.toml: run.json cannot store a value \(.*\bdate\b.*\): quote dates and times", settings.TASKS),
    ("[profile.sampling]\nx = 2026-12-23T10:00:00\n", "mine.toml: profile: run.json cannot store a value",
     settings.TASKS),
    *((f"[profile.sampling]\ntemperature = {value}\n", "run.json cannot store a value", ["score"])
      for value in NON_FINITE),
    ("profile = 3\n", "profile must be a table of settings", settings.TASKS),
    ("[profile.engines]\nx = 1\n", "unknown setting 'engines'", settings.TASKS),
    ("[profile.profile.engine]\nx = 1\n", "profile tables do not nest", settings.TASKS),
    ("answer_after = ", "not a valid TOML file", ["score"]),
    (None, "no such file", ["score"]),
])
def test_settings_files_are_refused(tmp_path, text, message, tasks):
    path = tmp_path / "mine.toml"
    if text is not None:
        path.write_text(text)
    for task in tasks:
        with pytest.raises(InputError, match=message) as raised:
            settings.load("m", "vllm", path, task=task)
        assert "\n" not in str(raised.value)


def test_an_unknown_task_is_refused():
    with pytest.raises(InputError, match="unknown task"):
        settings.load("m", "vllm", task="tags")


def test_overrides_that_are_allowed():
    allowed = ["request.prompt_cache_key=a", "request.top_p=0.9", "request.extra_body={top_k=20}",
               "retry_request.max_completion_tokens=4096"]
    assert settings.load("openai/gpt-6-luna", "api", overrides=allowed).request["prompt_cache_key"] == "a"
    allowed = ["engine.max_num_batched_tokens=8192", "engine.tokenizer_mode='auto'", "sampling.max_tokens=10"]
    assert settings.load("Qwen/Qwen3-0.6B", "vllm", overrides=allowed).engine["max_num_batched_tokens"] == 8192


def test_remote_code_needs_the_flag():
    """Neither a model's settings file nor --set may switch it on."""
    for model, overrides in (("org/my-MiMo-V2.6-Flash", []), ("m", ["engine.trust_remote_code=true"])):
        options = settings.load(model, "vllm", overrides=overrides)
        with pytest.raises(InputError, match="--trust-remote-code"):
            vllm.VLLMBackend(model, options)
        with pytest.raises(InputError, match="--trust-remote-code"):
            runner.planned_session("vllm", model, options)
        assert runner.planned_session("vllm", model, options, trust_remote_code=True)["engine"][
            "trust_remote_code"] is True
    assert "trust_remote_code" not in settings.load("m", "vllm").engine


def test_api_settings():
    luna = settings.load("openai/gpt-6-luna", "api")
    assert (luna.answer_after, luna.request) == ("", {"temperature": 1.0, "seed": 0})
    assert settings.load("openai/gpt-6-luna", "stub").request == {"temperature": 1.0, "seed": 0}
    assert settings.load("bifrost/gpt-6-luna", "api").request == {"temperature": 1.0, "seed": 0}
    assert settings.load("openai/other", "api").request == {"temperature": 1.0}
    recipe = settings.load("openai/gpt-6-luna", "api", overrides=["request.max_completion_tokens=1024",
                                                                  "retry_request.max_completion_tokens=4096"])
    assert recipe.retry_request == {"max_completion_tokens": 4096} and recipe.request["max_completion_tokens"] == 1024


def test_describe_keeps_runner_identities():
    """A run of prefs-bench described answer_after, template, sampling and the scoring rule: unchanged here."""
    options = settings.load("Qwen/Qwen3.5-122B-A10B", "vllm")
    assert list(settings.describe(options)) == ["answer_after", "template", "sampling", "scoring"]
    assert settings.describe(options)["scoring"] == 2
    api = settings.describe(settings.load("openai/gpt-6-luna", "api", overrides=["retry_request.seed=1"]))
    assert list(api) == ["answer_after", "template", "sampling", "request", "retry_request", "scoring"]
    described = settings.describe(options)
    described["template"]["enable_thinking"] = False
    assert options.template["enable_thinking"] is True  # a copy


def test_profile_task_uses_the_whole_context_and_scoring_keeps_its_defaults():
    """The profiler prompts of the benchmark reach 727,699 tokens (Qwen3 tokenizer), far over the scoring defaults:
    the profile task shortens those over 100,000 tokens and lets vLLM use the model's own context (-1), over a model
    file's scoring length too; sampling is the same for both tasks."""
    score, profile = settings.load("m", "vllm"), settings.load("m", "vllm", task="profile")
    assert score.engine["max_model_len"] == 32768 and profile.engine["max_model_len"] == -1
    assert {**profile.engine, "max_model_len": 32768} == score.engine
    assert settings.describe(profile) == {**settings.describe(score), "max_prompt_tokens": 100000}
    glm = settings.load("zai-org/GLM-5.3", "vllm", task="profile")
    assert glm.engine["max_model_len"] == -1 and glm.engine["kv_cache_dtype"] == "fp8_e4m3"
    assert glm.sampling["max_tokens"] == 65536
    assert settings.load("m", "vllm", overrides=["engine.max_model_len=131072"],
                         task="profile").engine["max_model_len"] == 131072  # --set wins
    only = ["profile.engine.max_model_len=65536"]
    assert settings.load("m", "vllm", overrides=only, task="profile").engine["max_model_len"] == 65536
    assert settings.load("m", "vllm", overrides=only).engine["max_model_len"] == 32768


def test_profile_table_of_a_settings_file(tmp_path):
    path = tmp_path / "mine.toml"
    path.write_text('[engine]\nmax_model_len = 8192\n[profile]\nanswer_after = ""\n'
                    '[profile.engine]\nmax_model_len = 262144\n[profile.sampling]\nmax_tokens = 4096\n')
    score, profile = settings.load("m", "vllm", path), settings.load("m", "vllm", path, task="profile")
    assert (score.engine["max_model_len"], score.sampling["max_tokens"], score.answer_after) == (8192, 16384,
                                                                                                 "</think>")
    assert (profile.engine["max_model_len"], profile.sampling["max_tokens"], profile.answer_after) == (262144, 4096,
                                                                                                       "")


def test_a_settings_file_of_the_user_overrides_the_profile_defaults(tmp_path):
    """A --settings file's [engine] applies to `profile` too (over the package's [profile.engine]); a model file of
    the package does not (test above: GLM)."""
    path = tmp_path / "mine.toml"
    path.write_text('[engine]\nmax_model_len = 65536\n')
    assert settings.load("m", "vllm", path, task="profile").engine["max_model_len"] == 65536
    path.write_text('[engine]\nmax_num_seqs = 8\n')
    assert settings.load("m", "vllm", path, task="profile").engine["max_model_len"] == -1


def test_the_prompt_limit_of_the_profile_task():
    """max_prompt_tokens: 100,000 for `profile` (both backend folders), none for `run`; only a set limit is part of
    the run's description, so that score runs and earlier profile runs keep their identity."""
    for backend, model in (("vllm", "m"), ("api", "openai/m"), ("stub", "stub")):
        assert settings.load(model, backend, task="profile").max_prompt_tokens == 100000
        assert settings.load(model, backend).max_prompt_tokens == 0
    for override in ("max_prompt_tokens=5000", "profile.max_prompt_tokens=5000"):
        assert settings.load("m", "vllm", overrides=[override], task="profile").max_prompt_tokens == 5000
    unlimited = settings.load("m", "vllm", overrides=["max_prompt_tokens=0"], task="profile")
    assert settings.describe(unlimited) == settings.describe(settings.load("m", "vllm"))
    assert settings.describe(settings.load("m", "vllm", task="profile"))["max_prompt_tokens"] == 100000
    with pytest.raises(InputError, match="applies to `textprefbench profile` only: set it as profile.max_prompt"):
        settings.load("m", "vllm", overrides=["max_prompt_tokens=5000"])
    for value in ("true", "-1", "2.5", "'many'"):
        with pytest.raises(InputError, match=r"^max_prompt_tokens \(0: no limit\) must be an integer >= 0, not "):
            settings.load("m", "vllm", overrides=[f"profile.max_prompt_tokens={value}"], task="profile")
