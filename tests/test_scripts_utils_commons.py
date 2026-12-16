import importlib
import sys
from pathlib import Path
from unittest.mock import patch, Mock

import pytest
from argparse import ArgumentParser, Namespace

# Add scripts directory to path
SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.append(str(SCRIPTS_DIR))

# Import functions to test from the script
commons_module = importlib.import_module("utils.commons")
get_results_file_prefix = commons_module.get_results_file_prefix
KeyValueAction = commons_module.KeyValueAction


class TestKeyValueAction:
    """Tests for KeyValueAction class."""

    def setup_method(self):
        """Set up test environment."""
        self.parser = ArgumentParser()
        self.action = KeyValueAction(
            option_strings=['--test-param'],
            dest='test_params'
        )

    def test_init(self):
        """Test initialization of KeyValueAction."""
        assert self.action.option_strings == ['--test-param']
        assert self.action.dest == 'test_params'
        assert self.action.nargs is None

    def test_call_simple_values(self):
        """Test KeyValueAction with simple values."""
        namespace = Namespace()

        # Integer
        self.action(self.parser, namespace, 'num=42', '--test-param')
        assert namespace.test_params == {'num': 42}

        # Float
        self.action(self.parser, namespace, 'pi=3.14', '--test-param')
        assert namespace.test_params == {'num': 42, 'pi': 3.14}

        # String
        self.action(self.parser, namespace, 'greeting=hello', '--test-param')
        assert namespace.test_params == {'num': 42, 'pi': 3.14, 'greeting': 'hello'}

        # Boolean
        self.action(self.parser, namespace, 'flag=True', '--test-param')
        assert namespace.test_params == {'num': 42, 'pi': 3.14, 'greeting': 'hello', 'flag': True}

    def test_call_complex_values(self):
        """Test KeyValueAction with complex values."""
        namespace = Namespace()

        # List
        self.action(self.parser, namespace, 'numbers=[1, 2, 3]', '--test-param')
        assert namespace.test_params == {'numbers': [1, 2, 3]}

        # Dictionary
        self.action(self.parser, namespace, 'config={"a": 1, "b": 2}', '--test-param')
        assert namespace.test_params == {'numbers': [1, 2, 3], 'config': {'a': 1, 'b': 2}}

    def test_call_nonliteral_values(self):
        """Test KeyValueAction with values that can't be parsed as literals."""
        namespace = Namespace()

        # Regular string without quotes
        self.action(self.parser, namespace, 'text=hello world', '--test-param')
        assert namespace.test_params == {'text': 'hello world'}

        # Invalid Python syntax
        self.action(self.parser, namespace, 'invalid={1:}', '--test-param')
        assert namespace.test_params == {'text': 'hello world', 'invalid': '{1:}'}

    def test_call_no_separator(self):
        """Test KeyValueAction with no separator."""
        namespace = Namespace()
        mock_parser = Mock()

        # Should raise an error
        self.action(mock_parser, namespace, 'invalid_format', '--test-param')
        mock_parser.error.assert_called_once()
        assert "expects KEY=VALUE" in mock_parser.error.call_args[0][0]

    def test_call_create_dict(self):
        """Test KeyValueAction when the dictionary doesn't exist yet."""
        namespace = Namespace()

        # First call creates the dict
        self.action(self.parser, namespace, 'first=1', '--test-param')
        assert namespace.test_params == {'first': 1}


class TestGetResultsFilePrefix:

    @patch('utils.commons.datetime')
    def test_get_results_file_prefix(self, mock_datetime):
        """Test the file prefix generation."""
        # Mock datetime to return a fixed value
        mock_datetime.now.return_value.strftime.return_value = "2023-01-01_12-00-00"

        # Test with standard model name
        prefix = get_results_file_prefix("model1")
        assert prefix == "2023-01-01_12-00-00_model1"

        # Test with model name containing special characters
        prefix = get_results_file_prefix("model@with!special#chars")
        assert prefix == "2023-01-01_12-00-00_model_with_special_chars"

        # Verify datetime was called with correct format
        mock_datetime.now.return_value.strftime.assert_called_with("%Y-%m-%d_%H-%M-%S")


class TestValidateTrainPairsForSplit:
    """Guard against supervised-tabular training-data leaks."""

    validate = staticmethod(commons_module.validate_train_pairs_for_split)

    def test_eval_points_file_rejected_for_any_split(self):
        ep = "/x/eval_points/eval-points_amazon_toys_validation_seed-123.pkl"
        for split in ("validation", "test"):
            with pytest.raises(ValueError, match="EVAL-POINTS"):
                self.validate(ep, split)

    def test_validation_requires_profile_only(self):
        # Eval-inclusive val pairs leak the held-out validation targets.
        with pytest.raises(ValueError, match="profile-only"):
            self.validate("/x/train_tabular/val_pairs_random_5x.pkl", "validation")
        # val_test_pairs also carry validation eval interactions as positives.
        with pytest.raises(ValueError, match="profile-only"):
            self.validate("/x/train_tabular/val_test_pairs_random_5x.pkl", "validation")

    def test_profile_only_accepted_for_validation(self):
        # Should not raise.
        self.validate(
            "/x/train_tabular/val_pairs_random_5x_profile-only.pkl", "validation")

    def test_val_test_pairs_accepted_for_test(self):
        # Should not raise.
        self.validate("/x/train_tabular/val_test_pairs_random_5x.pkl", "test")

    def test_test_with_non_val_test_pairs_warns_but_passes(self, caplog):
        # Suboptimal (val-only) but not a leak -> warning, no raise.
        self.validate("/x/train_tabular/val_pairs_random_5x.pkl", "test")

    def test_none_inputs_disable_check(self):
        # No split or no path -> no-op (e.g. profile-generation callers).
        self.validate(None, "validation")
        self.validate("/x/eval-points_anything.pkl", None)


class TestModelSeed:
    """Eval param ``model_seed``: the fit seed of a seeded baseline; an error for a model that takes no fit seed."""

    resolve = staticmethod(commons_module.resolve_baseline_classifier)

    def test_sets_the_fit_seed_of_a_seeded_baseline(self):
        assert self.resolve("random_baseline", seed=42).seed == 42
        assert self.resolve("random_baseline", seed=42, model_seed=7).seed == 7

    @pytest.mark.parametrize("model_name", ["azure/gpt-5", "openai/gpt-5-mini", "review_count_baseline"])
    def test_is_refused_for_a_model_without_a_fit_seed(self, model_name):
        with pytest.raises(ValueError, match="model_seed=7 .* takes no fit seed"):
            self.resolve(model_name, seed=42, model_seed=7)

    def test_without_it_nothing_changes(self):
        assert self.resolve("azure/gpt-5", seed=42) is None
        assert self.resolve("review_count_baseline", seed=42) is not None

    def test_goodreads_eval_script(self, tmp_path):
        """run_goodreads_interactions_eval: the classifier gets model_seed, the split keeps --seed; no LLM takes it."""
        import _goodreads_fixtures as fx

        inputs = fx.prepare_inputs(tmp_path)

        def run(name, model_name, eval_params):
            (tmp_path / name).mkdir()
            return fx.run_eval(db_path=inputs["db_path"], results_dir=tmp_path / name, model_name=model_name,
                               eval_split="test", profiles_path=inputs["profiles_test"], eval_points_path=None,
                               eval_params=eval_params)

        default = run("default", "random_baseline", fx.POPULARITY_EVAL_PARAMS)
        seeded = run("seeded", "random_baseline", {**fx.POPULARITY_EVAL_PARAMS, "model_seed": 7})
        split_seed = fx.SPLIT_KWARGS["seed"]
        assert (default["classifier_details"]["seed"], seeded["classifier_details"]["seed"]) == (split_seed, 7)
        assert default["data_details"]["seed"] == seeded["data_details"]["seed"] == split_seed
        assert default["data_details"]["user_ids_hash"] == seeded["data_details"]["user_ids_hash"]
        with pytest.raises(ValueError, match="takes no fit seed"):
            run("llm", "azure/gpt-5", {**fx.POPULARITY_EVAL_PARAMS, "model_seed": 7})


if __name__ == "__main__":
    pytest.main([__file__])
