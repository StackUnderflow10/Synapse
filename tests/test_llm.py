import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from app.generation.llm import LLMService, LLMServiceError


class TestLLMService(unittest.TestCase):

    def test_successful_generation(self):
        client = Mock()
        client.chat.return_value = SimpleNamespace(
            message=SimpleNamespace(
                content="  Grounded research answer.  "
            )
        )

        llm = LLMService(client=client)

        result = llm.generate(
            "You are a research assistant.",
            "Explain multi-head attention.",
        )

        self.assertEqual(result, "Grounded research answer.")

        client.chat.assert_called_once()

        kwargs = client.chat.call_args.kwargs

        self.assertEqual(kwargs["model"], "qwen2.5:3b")
        self.assertEqual(kwargs["options"]["temperature"], 0.1)
        self.assertFalse(kwargs["stream"])

    def test_request_timeout_is_reported(self):
        client = Mock()
        client.chat.side_effect = TimeoutError("Request timed out")

        llm = LLMService(client=client)

        with self.assertRaisesRegex(
            LLMServiceError, "TimeoutError"
        ):
            llm.generate("System prompt", "User prompt")

    def test_empty_response_is_rejected(self):
        client = Mock()
        client.chat.return_value = SimpleNamespace(
            message=SimpleNamespace(content="   ")
        )

        llm = LLMService(client=client)

        with self.assertRaisesRegex(
            LLMServiceError, "empty response"
        ):
            llm.generate("System prompt", "User prompt")


if __name__ == "__main__":
    unittest.main()