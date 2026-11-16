
import ollama


class LLMService:

    def __init__(self, model="qwen2.5:3b"):
        """
        Initialize the LLM service.

        model: Name of the model installed in Ollama.
        """
        self.model = model

    def generate(self, system_prompt, user_prompt):
        """
        Generate a response using the local Ollama model.

        system_prompt: Instructions that define the model's behavior.
        user_prompt: The actual task or question.
        """

        response = ollama.chat(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ]
        )

        return response.message.content
