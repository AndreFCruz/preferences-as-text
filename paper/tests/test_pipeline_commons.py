"""Tests of the entry points' helpers: paper_tooling.pipeline.commons."""
from argparse import ArgumentParser, Namespace
from unittest.mock import Mock

import pytest

from paper_tooling.pipeline.commons import KeyValueAction, hash_dict, sanitize_name


def _action() -> KeyValueAction:
    return KeyValueAction(option_strings=["--test-param"], dest="test_params")


@pytest.mark.parametrize("text, value", [
    pytest.param("num=42", 42, id="int"), pytest.param("pi=3.14", 3.14, id="float"),
    pytest.param("greeting=hello", "hello", id="string"), pytest.param("flag=True", True, id="bool"),
    pytest.param("numbers=[1, 2, 3]", [1, 2, 3], id="list"),
    pytest.param('config={"a": 1, "b": 2}', {"a": 1, "b": 2}, id="dict"),
    pytest.param("text=hello world", "hello world", id="unquoted_text"),
    pytest.param("invalid={1:}", "{1:}", id="invalid_syntax_kept_as_string"),
])
def test_key_value_action_parses_the_value(text, value):
    namespace = Namespace()   # the first value creates the dict
    _action()(ArgumentParser(), namespace, text, "--test-param")
    assert namespace.test_params == {text.split("=")[0]: value}


def test_key_value_action_collects_the_values_in_one_dict():
    parser = ArgumentParser()
    parser.add_argument("--p", action=KeyValueAction)
    assert parser.parse_args(["--p", "a=1", "--p", "b=[1]"]).p == {"a": 1, "b": [1]}


def test_key_value_action_needs_a_separator():
    parser = Mock()
    _action()(parser, Namespace(), "invalid_format", "--test-param")
    parser.error.assert_called_once()
    assert "expects KEY=VALUE" in parser.error.call_args[0][0]


def test_sanitize_name():
    assert sanitize_name("model@with!special#chars") == "model_with_special_chars"
    assert sanitize_name("org/Some-Model", omit_org=True) == "some_model"


def test_hash_dict_does_not_depend_on_the_key_order():
    digest = hash_dict({"b": 2, "a": 1})
    assert digest == hash_dict({"a": 1, "b": 2}) != hash_dict({"a": 1, "b": 3}) and len(digest) == 8
