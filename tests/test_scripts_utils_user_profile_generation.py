import importlib
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.append(str(SCRIPTS_DIR))

user_profile_module = importlib.import_module("utils.user_profile_generation")
generate_eval_points_if_requested = user_profile_module.generate_eval_points_if_requested
maybe_subsample_users = user_profile_module.maybe_subsample_users

from llms_for_md.generic_data.user import BaseUser, UserType  # noqa: E402


class DummyUser(BaseUser):
    """Simple test double for :class:`BaseUser`.

    Parameters
    ----------
    user_id : str
        Identifier assigned to the dummy instance.
    user_type : UserType, optional
        Type used to initialize the base class.
    """

    def __init__(self, user_id: str, user_type: UserType = UserType.PROFILE) -> None:
        super().__init__(user_type=user_type)
        self._user_id = user_id

    def get_user_id(self) -> str:
        return self._user_id

    def get_interactions_sorted(self) -> list[Any]:
        return []

    def get_items(self) -> list[Any]:
        return []

    def describe(self, **kwargs) -> str:
        return "dummy"

    def split_interactions_on_date(
        self,
        cutoff_date: datetime,
    ) -> tuple[list[Any], list[Any]]:
        return [], []


class DummyEvalDataSplit:
    """Lightweight stand-in for :class:`UserInteractionsEvalDataSplit`.

    Notes
    -----
    Only the attributes accessed by the helper functions are implemented.
    """

    def __init__(self) -> None:
        self.test_users = [DummyUser("test-full")]
        self.test_users_profile_data = [DummyUser("test-profile")]
        self.test_users_eval_data = [DummyUser("test-eval")]
        self.val_users = [DummyUser("val-full")]
        self.val_users_profile_data = [DummyUser("val-profile")]
        self.val_users_eval_data = [DummyUser("val-eval")]
        self._seed = 7
        self.kwargs: dict[str, Any] | None = None
        self.db = type("DummyDB", (), {"_interactions_table": "dummy_interactions"})()

    def hash(self) -> str:
        return "dummyhash"

    def generation_hash(self, **generation_params) -> str:
        # Keep this a valid "hash-like" suffix for filename tests.
        # The production implementation hashes split details + generation_params.
        return "deadbeef"

    def generate_evaluation_data_points(self, **kwargs) -> Iterator[str]:
        self.kwargs = kwargs
        yield "dp-1"
        yield "dp-2"


class StubSerializedProfiles:
    """Track ``apply_to_users`` invocations.

    Notes
    -----
    Mimics the :class:`SerializedUserProfiles` API surface required by the
    helper routines.
    """

    def __init__(self) -> None:
        self.applied_groups: list[list[DummyUser]] = []

    def apply_to_users(self, users: list[DummyUser]) -> None:
        self.applied_groups.append(users)


def test_maybe_subsample_users_is_deterministic(monkeypatch):
    users = [DummyUser(f"user-{idx}") for idx in range(5)]

    class DummyRandomState:
        def __init__(self, seed: int) -> None:
            self.seed = seed

        def choice(self, population, size: int, replace: bool = False):
            assert replace is False
            return population[:size]

    monkeypatch.setattr(
        "utils.user_profile_generation.np.random.RandomState",
        DummyRandomState,
    )

    sampled = maybe_subsample_users(users, n_eval_users=3, seed=42)

    assert [user.get_user_id() for user in sampled] == ["user-0", "user-1", "user-2"]


def test_generate_eval_points_if_requested(tmp_path):
    split = DummyEvalDataSplit()
    serialized_profiles = StubSerializedProfiles()

    eval_points = generate_eval_points_if_requested(
        eval_points_dir=tmp_path,
        eval_split="test",
        eval_data_split=split,
        eval_params={},
        serialized_profiles=serialized_profiles,
        model_name="gpt-test",
    )

    assert len(serialized_profiles.applied_groups) == 3
    assert serialized_profiles.applied_groups[0] is split.test_users
    assert eval_points == ["dp-1", "dp-2"]
    assert split.kwargs == {
        "filter_users_without_profiles": True,
        "eval_split": "test",
    }
    saved_files = list(tmp_path.glob("eval-points_*"))
    assert len(saved_files) == 1
    assert "split-dummyhash" in saved_files[0].name
    assert saved_files[0].name.endswith("_deadbeef.pkl")