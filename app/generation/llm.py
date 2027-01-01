import ollama


class LLMServiceError(RuntimeError):
    """Raised when local LLM generation fails."""


class LLMService:

    DEFAULT_OPTIONS = {
        "temperature": 0.1,
        "top_p": 0.9,
        "num_predict": 512,
        "repeat_penalty": 1.1,
        "seed": 42,
    }

    def __init__(
        self,
        model="qwen2.5:3b",
        timeout=180.0,
        options=None,
        keep_alive="5m",
        client=None,
    ):
        self.model = model
        self.timeout = timeout
        self.keep_alive = keep_alive

        self.options = {
            **self.DEFAULT_OPTIONS,
            **(options or {}),
        }

        self.client = (
            client
            if client is not None
            else ollama.Client(timeout=timeout)
        )

    def generate(self, system_prompt, user_prompt, options=None, format=None):
        """
        Generate a response using the local Ollama model.

        Optional per-request options override the service defaults.
        """

        generation_options = {
            **self.options,
            **(options or {}),
        }

        chat_kwargs = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "options": generation_options,
            "keep_alive": self.keep_alive,
            "stream": False,
        }
        if format is not None:
            chat_kwargs["format"] = format

        try:
            response = self.client.chat(**chat_kwargs)

        except ollama.ResponseError as error:
            raise LLMServiceError(
                f"Ollama rejected the request for model "
                f"'{self.model}': {error}"
            ) from error

        except ollama.RequestError as error:
            raise LLMServiceError(
                f"Invalid Ollama request: {error}"
            ) from error

        except ConnectionError as error:
            raise LLMServiceError(
                "Cannot connect to Ollama. Check that the "
                "Ollama application is running."
            ) from error

        except Exception as error:
            raise LLMServiceError(
                f"Ollama generation failed "
                f"({type(error).__name__}): {error}"
            ) from error

        content = response.message.content

        if not isinstance(content, str) or not content.strip():
            raise LLMServiceError(
                "Ollama returned an empty response."
            )

        return content.strip()