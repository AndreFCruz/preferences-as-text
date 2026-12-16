"""Fixtures for pytest tests in the project.

This module also sets up stub modules for optional dependencies (torch,
litellm, sentence_transformers, transformers) that may not be
installed in CI environments.
"""
import sys
import types
from pathlib import Path

import pytest


def _ensure_stub_modules() -> None:  # noqa: C901
    """Install stub modules for optional dependencies if they are not available.

    This function must be called before any test imports to ensure the stubs
    are in place during test collection.
    """
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        class _Cuda:
            @staticmethod
            def is_available() -> bool:
                return False

            @staticmethod
            def is_bf16_supported() -> bool:
                return False

        class _MPS:
            @staticmethod
            def is_available() -> bool:
                return False

        # Create a minimal Tensor class stub for type annotations
        class _Tensor:
            pass

        torch_stub = types.SimpleNamespace(
            cuda=_Cuda(),
            backends=types.SimpleNamespace(mps=_MPS()),
            bfloat16="bf16",
            float16="fp16",
            Tensor=_Tensor,
        )
        sys.modules["torch"] = torch_stub

    if "litellm" not in sys.modules:
        litellm_stub = types.ModuleType("litellm")
        utils_module = types.SimpleNamespace(get_valid_models=lambda **_: [])
        litellm_stub.utils = utils_module
        sys.modules["litellm"] = litellm_stub

    if "sentence_transformers" not in sys.modules:
        st_module = types.ModuleType("sentence_transformers")

        class SentenceTransformer:  # pragma: no cover - helper stub
            def __init__(self, *args, **kwargs) -> None:
                self.device = types.SimpleNamespace(type="cpu")

            def to(self, device: str) -> None:
                self.device = types.SimpleNamespace(type=device)

        st_module.SentenceTransformer = SentenceTransformer
        sys.modules["sentence_transformers"] = st_module

    try:
        import xgboost  # noqa: F401
    except ModuleNotFoundError:
        xgb_module = types.ModuleType("xgboost")

        class XGBClassifier:  # pragma: no cover - helper stub
            def __init__(self, **kwargs) -> None:
                self._params = kwargs

            def fit(self, X, y, **kwargs):
                return self

            def predict_proba(self, X):
                import numpy as _np
                return _np.full((len(X), 2), 0.5)

            def score(self, X, y):
                return 0.5

        xgb_module.XGBClassifier = XGBClassifier
        sys.modules["xgboost"] = xgb_module

    if "transformers" not in sys.modules:
        transformers_module = types.ModuleType("transformers")

        class AutoTokenizer:  # pragma: no cover - helper stub
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                instance = cls()
                instance.pad_token = None
                instance.eos_token = "<eos>"
                instance.padding_side = "right"
                return instance

            def add_special_tokens(self, tokens):
                self.pad_token = tokens.get("pad_token")

        class AutoModelForCausalLM:  # pragma: no cover - helper stub
            def __init__(self) -> None:
                self.generation_config = types.SimpleNamespace(
                    pad_token_id=None,
                    eos_token_id=[42],
                )

            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                return cls()

            def to(self, device: str) -> None:
                return None

        transformers_module.AutoTokenizer = AutoTokenizer
        transformers_module.AutoModelForCausalLM = AutoModelForCausalLM
        sys.modules["transformers"] = transformers_module

    if "wandb" not in sys.modules:
        # wandb is optional in production (opt-in via ``--wandb-project``)
        # and absent from CI. ``_maybe_init_wandb_run`` already catches
        # ImportError defensively, but stub it so any test that constructs
        # ``WANDB_*``-bearing classifier details can import without warnings.
        wandb_module = types.ModuleType("wandb")

        class _RunStub:  # pragma: no cover - helper stub
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def log(self, *args, **kwargs):
                return None

            def finish(self, *args, **kwargs):
                return None

        def _init(**kwargs):  # pragma: no cover
            return _RunStub(**kwargs)

        wandb_module.init = _init
        wandb_module.Run = _RunStub
        sys.modules["wandb"] = wandb_module


# Install stubs BEFORE any test imports occur during collection
_ensure_stub_modules()


# Add scripts/ and its categorized subdirs (results/, analysis/,
# tools/) to sys.path so tests can do bare imports of either a top-level
# pipeline script or a moved utility module without knowing where it lives.
# scripts/utils/ stays a real package (has __init__.py) so it's reachable
# via "from utils.<x>" with just scripts/ on the path.
_SCRIPTS_ROOT = Path(__file__).resolve().parent.parent / "scripts"
_SCRIPTS_PATHS = [_SCRIPTS_ROOT] + [
    p for p in (_SCRIPTS_ROOT / sub for sub in ("results", "analysis", "tools"))
    if p.is_dir()
]
for _p in _SCRIPTS_PATHS:
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)


@pytest.fixture(params=[
    # Test case 1: Long message at the end
    [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "a tree " * 10_000}  # Very long message
    ],
    # Test case 2: Long message in the middle
    [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "a tree " * 10_000},  # Very long message
        {"role": "assistant", "content": "I'll help you with trees."}
    ],
    # Test case 3: Multiple messages of similar length
    [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "A " * 5000},
        {"role": "assistant", "content": "B " * 5000},
        {"role": "user", "content": "C " * 5000}
    ],
    # Test case 4: Mixed message lengths with long system prompt
    [
        {"role": "system", "content": "You are a helpful assistant. " * 5000},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": "Tell me about trees. " * 500}
    ],
    # Test case 5: Short content but many messages
    [{"role": ("user" if i % 2 == 0 else "assistant"), "content": f"Message {i}" * 100}
     for i in range(20)]
], ids=["long_end", "long_middle", "multiple_similar", "long_system", "many_messages"])
def test_messages(request):
    """Fixture providing various message configurations for testing.

    Parameters
    ----------
    request : pytest.FixtureRequest
        The pytest request object

    Returns
    -------
    list
        A list of message dictionaries with different configurations
    """
    return request.param
