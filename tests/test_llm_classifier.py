"""
Test suite for LLMClassifier.

These tests mock the APIClient to avoid making actual API calls.
"""
import numpy as np
from unittest.mock import patch, MagicMock
import pytest

from llms_for_md.classifiers import LLMClassifier

from mock_objects import MockResponse, MockEvalDataPoint


class TestLLMClassifier:
    """Test suite for LLMClassifier class."""

    def test_init(self):
        """Test initialization of LLMClassifier."""
        model_name = "gpt-3.5-turbo"
        classifier = LLMClassifier(
            model_name=model_name,
            answer_regex=r"\[\[(?P<answer>[a-zA-Z])\]\]",
            system_prompt="Test prompt",
            correct_order_bias=True,
            max_api_rpm=100,
            max_api_tpm=1000,
            batch_size=10,
            seed=42,
        )

        assert classifier.model_name == model_name
        assert classifier.answer_regex == r"\[\[(?P<answer>[a-zA-Z])\]\]"
        assert classifier.system_prompt == "Test prompt"
        assert classifier.correct_order_bias is True
        assert classifier.max_api_rpm == 100
        assert classifier.max_api_tpm == 1000
        assert classifier.batch_size == 10
        assert classifier.seed == 42
        assert classifier.inference_kwargs["temperature"] == 1.0
        assert classifier.inference_kwargs["seed"] == 42

    @patch('llms_for_md.classifiers.llm_base.APIClient')
    def test_fit_not_implemented(self, mock_api_client):
        """Test that fit method raises NotImplementedError."""
        classifier = LLMClassifier(
            model_name="gpt-3.5-turbo",
            answer_regex="Test regex",
            system_prompt="Test prompt",
        )
        with pytest.raises(NotImplementedError):
            classifier.fit([])

    @patch('llms_for_md.classifiers.llm_base.APIClient')
    def test_history_property(self, mock_api_client):
        """Test history property returns API client history."""
        mock_history = [{"request": "test", "content": "response"}]
        mock_api_client.return_value.history = mock_history

        classifier = LLMClassifier(
            model_name="gpt-3.5-turbo",
            answer_regex="Test regex",
            system_prompt="Test prompt",
        )
        assert classifier.history == mock_history

    @patch('llms_for_md.classifiers.llm_base.APIClient')
    def test_details_property(self, mock_api_client):
        """Test details property returns expected information."""
        classifier = LLMClassifier(
            model_name="gpt-3.5-turbo",
            answer_regex="test_regex",
            system_prompt="test_prompt",
            correct_order_bias=True,
            max_api_rpm=100,
            max_api_tpm=1000,
            batch_size=10,
            seed=42,
        )

        details = classifier.details
        assert details["class_name"] == "LLMClassifier"
        assert details["model_name"] == "gpt-3.5-turbo"
        assert details["answer_regex"] == "test_regex"
        assert details["system_prompt"] == "test_prompt"
        assert details["correct_order_bias"] is True
        assert details["max_api_rpm"] == 100
        assert details["batch_size"] == 10
        assert details["seed"] == 42
        assert "inference_kwargs" in details

    @patch('llms_for_md.classifiers.llm_base.APIClient')
    def test_parse_response(self, mock_api_client):
        """Test response parsing with different regex patterns."""
        classifier = LLMClassifier(
            model_name="gpt-3.5-turbo",
            answer_regex=r"\[\[(?P<answer>[a-zA-Z])\]\]",
            system_prompt="Test prompt",
        )

        # Test successful parsing
        mock_response = MockResponse(content="Test [[A]]")
        answer, cot = classifier._parse_response(mock_response)
        assert answer == "A"
        assert cot == "Test [[A]]"

        # Test failed parsing
        mock_response = MockResponse(content="Test without answer")
        answer, cot = classifier._parse_response(mock_response)
        assert answer is None
        assert cot == "Test without answer"

    @patch('llms_for_md.classifiers.llm_base.APIClient')
    def test_complete_prompt_responses(self, mock_api_client):
        """Test prompt completion with retries."""
        # Setup mock API client
        mock_client = MagicMock()
        mock_client.make_requests_with_retries.side_effect = [
            [MockResponse(content="Test [[A]]")],       # 1st function call
            [MockResponse(content="Test [[B]]"), MockResponse(content="Test [[C]]")],   # 2nd call
        ]
        mock_api_client.return_value = mock_client

        classifier = LLMClassifier(
            model_name="gpt-3.5-turbo",
            answer_regex=r"\[\[(?P<answer>[a-zA-Z])\]\]",
            system_prompt="Test prompt",
        )

        # Test single prompt
        results = classifier.complete_prompt_responses("Test prompt")
        assert len(results) == 1
        assert results[0][0] == "A"
        assert results[0][1] == "Test [[A]]"

        # Test multiple prompts
        results = classifier.complete_prompt_responses(["Test prompt 1", "Test prompt 2"])
        assert len(results) == 2
        assert results[0][0] == "B"
        assert results[1][0] == "C"

    @patch('llms_for_md.classifiers.llm_base.APIClient')
    def test_complete_prompt_responses_with_retries(self, mock_api_client):
        """Test prompt completion with retries when parsing fails initially.

        This test verifies that:
        1. When _parse_response fails to find a valid answer, the request is retried
        2. The retry mechanism works up to max_retries times
        3. After max_retries, failed requests return (None, None)
        4. The order of results is preserved even when some requests fail
        """
        # Setup mock API client with side effects
        mock_client = MagicMock()
        mock_client.make_requests_with_retries.side_effect = [
            # First batch - some responses without valid answers
            [
                MockResponse(content="Invalid response 1"),
                MockResponse(content="Test [[B]]"),
                MockResponse(content="Invalid response 2"),
            ],
            # Second batch - retry responses
            [
                MockResponse(content="Test [[A]]"),
                MockResponse(content="Test [[C]]"),
            ],
        ]
        mock_api_client.return_value = mock_client

        classifier = LLMClassifier(
            model_name="gpt-3.5-turbo",
            answer_regex=r"\[\[(?P<answer>[a-zA-Z])\]\]",
            system_prompt="Test prompt",
            batch_size=1000,
        )

        # Test prompts with some that will fail parsing initially
        prompts = ["prompt1", "prompt2", "prompt3"]
        results = classifier.complete_prompt_responses(prompts, max_retries_invalid_answers=1)

        # Verify results
        assert len(results) == 3
        # First prompt failed parsing initially, succeeded on retry
        assert results[0][0] == "A"
        assert results[0][1] == "Test [[A]]"
        # Second prompt succeeded immediately
        assert results[1][0] == "B"
        assert results[1][1] == "Test [[B]]"
        # Third prompt failed parsing initially, succeeded on retry
        assert results[2][0] == "C"
        assert results[2][1] == "Test [[C]]"

        # Verify API was called twice (initial + retry)
        assert mock_client.make_requests_with_retries.call_count == 2

    @patch('llms_for_md.classifiers.llm_base.APIClient')
    def test_complete_prompt_responses_max_retries_exceeded(self, mock_api_client):
        """Test prompt completion when max retries are exceeded.

        This test verifies that:
        1. When max_retries is 0, no retries are attempted
        2. Failed requests return (None, None) immediately
        3. The order of results is preserved
        """
        # Setup mock API client with responses that will fail parsing
        mock_client = MagicMock()
        mock_client.make_requests_with_retries.return_value = [
            MockResponse(content="Invalid response 1"),
            MockResponse(content="Invalid response 2"),
            MockResponse(content="Invalid response 3"),
        ]
        mock_api_client.return_value = mock_client

        classifier = LLMClassifier(
            model_name="gpt-3.5-turbo",
            answer_regex=r"\[\[(?P<answer>[a-zA-Z])\]\]",
            system_prompt="Test prompt",
        )

        # Test prompts with max_retries=0
        prompts = ["prompt1", "prompt2", "prompt3"]
        results = classifier.complete_prompt_responses(prompts, max_retries_invalid_answers=0)

        # Verify results
        assert len(results) == 3
        # All results should be (None, "<message>") since responses are invalid and no retries were attempted
        assert all(result[0] is None for result in results)

        # Verify API was called only once (no retries)
        assert mock_client.make_requests_with_retries.call_count == 1

    @patch('llms_for_md.classifiers.llm_base.APIClient')
    def test_get_scores_from_choice_answer(self, mock_api_client):
        """Test score mapping from choice answers."""
        classifier = LLMClassifier(
            model_name="gpt-3.5-turbo",
            answer_regex=r"\[\[(?P<answer>[a-zA-Z])\]\]",
            system_prompt="Test prompt",
        )

        # Test valid answers
        assert np.array_equal(classifier._get_score_from_text_answer("A"), np.array([1.0, 0.0]))
        assert np.array_equal(classifier._get_score_from_text_answer("B"), np.array([0.0, 1.0]))
        assert np.array_equal(classifier._get_score_from_text_answer("C"), np.array([0.5, 0.5]))

        # Test invalid answer
        assert np.array_equal(classifier._get_score_from_text_answer("X"), np.array([0.5, 0.5]))

    @patch('llms_for_md.classifiers.llm_base.APIClient')
    def test_predict_proba_binary_without_order_bias(self, mock_api_client):
        """Test binary probability prediction without order bias correction."""
        # Setup mock API client
        mock_client = MagicMock()
        mock_client.make_requests_with_retries.return_value = [
            MockResponse(content="Test [[A]]"),
            MockResponse(content="Test [[B]]"),
        ]
        mock_api_client.return_value = mock_client

        classifier = LLMClassifier(
            model_name="gpt-3.5-turbo",
            answer_regex=r"\[\[(?P<answer>[a-zA-Z])\]\]",
            system_prompt="Test prompt",
            batch_size=2,
            correct_order_bias=False,
        )

        # Create test samples
        samples = [
            MockEvalDataPoint("text1", "text2"),
            MockEvalDataPoint("text3", "text4"),
        ]

        # Test prediction
        predictions = classifier.predict_proba(samples, show_pbar=False)
        assert predictions.shape == (2, 2)
        # Should only use original order predictions
        assert np.array_equal(predictions[0], np.array([1.0, 0.0]))
        assert np.array_equal(predictions[1], np.array([0.0, 1.0]))

    @patch('llms_for_md.classifiers.llm_base.APIClient')
    def test_predict_proba_binary_with_order_bias(self, mock_api_client):
        """Test binary probability prediction with order bias correction."""
        # Setup mock API client
        mock_client = MagicMock()
        # Original order responses
        mock_client.make_requests_with_retries.side_effect = [
            # First batch - original order
            [
                MockResponse(content="Test [[A]]"),
                MockResponse(content="Test [[B]]"),
                MockResponse(content="Test [[A]]"),
            ],
            # Second batch - reversed order
            [
                MockResponse(content="Test [[B]]"),
                MockResponse(content="Test [[A]]"),
                MockResponse(content="Test [[C]]"),
            ],
        ]
        mock_api_client.return_value = mock_client

        classifier = LLMClassifier(
            model_name="gpt-3.5-turbo",
            answer_regex=r"\[\[(?P<answer>[a-zA-Z])\]\]",
            system_prompt="Test prompt",
            batch_size=2,
            correct_order_bias=True,
        )

        # Create test samples
        samples = [
            MockEvalDataPoint("text1", "text2"),
            MockEvalDataPoint("text3", "text4"),
        ]

        # Test prediction
        predictions = classifier.predict_proba(samples, show_pbar=False)
        assert predictions.shape == (3, 2)
        # Should average the original and reversed order predictions
        assert np.array_equal(predictions[0], np.array([1.0, 0.0]))
        assert np.array_equal(predictions[1], np.array([0.0, 1.0]))
        assert np.array_equal(predictions[2], np.array([0.75, 0.25]))

    @patch('llms_for_md.classifiers.llm_base.LLMClassifier.complete_prompt_responses')
    def test_predict_proba_batch_with_exhausted_retries(self, mock_complete_prompt_responses):
        """Test _predict_proba_batch when complete_prompt_responses exhausts retries.

        This test verifies that:
        1. When complete_prompt_responses returns None for some samples (exhausted retries)
        2. _predict_proba_batch handles these None values as ambivalent choices
        3. The resulting scores correctly reflect equal probability (0.5, 0.5) for samples with None responses
        """
        # Mock complete_prompt_responses to return some valid responses and some None values
        mock_complete_prompt_responses.side_effect = [
            # Original order responses - one valid, one None
            [
                ("A", "Test [[A]]"),           # Valid response
                (None, None),                  # Exhausted retries
                ("B", "Test [[B]]"),           # Valid response
            ],
            # Reversed order responses - different pattern of None values
            [
                (None, None),                  # Exhausted retries
                ("B", "Test [[B]]"),           # Valid response
                (None, None),                  # Exhausted retries
            ],
        ]

        classifier = LLMClassifier(
            model_name="gpt-3.5-turbo",
            answer_regex=r"\[\[(?P<answer>[a-zA-Z])\]\]",
            system_prompt="Test prompt",
            correct_order_bias=True,
        )

        # Create test samples
        samples = [
            MockEvalDataPoint("text1", "text2"),
            MockEvalDataPoint("text3", "text4"),
            MockEvalDataPoint("text5", "text6"),
        ]

        # Test _predict_proba_batch directly
        predictions = classifier._predict_proba_batch(samples)

        # Verify shape and values
        assert predictions.shape == (3, 2)

        # First sample: Valid "A" in original, None in reversed - should average [1.0, 0.0] and [0.5, 0.5]
        assert np.array_equal(predictions[0], np.array([0.75, 0.25]))

        # Second sample: None in original, "B" in reversed - should average [0.5, 0.5] and [1.0, 0.0] (reversed)
        assert np.array_equal(predictions[1], np.array([0.75, 0.25]))

        # Third sample: Valid "B" in original, None in reversed - should average [0.0, 1.0] and [0.5, 0.5]
        assert np.array_equal(predictions[2], np.array([0.25, 0.75]))


if __name__ == "__main__":
    pytest.main([__file__])
