
from app.generation.llm import LLMService


# Initialize our local LLM
llm = LLMService()

# Give the model instructions
system_prompt = """
You are a helpful AI assistant.
Answer clearly and concisely.
"""

# Ask a question
user_prompt = """
Explain what a transformer architecture is
in three simple sentences.
"""

# Generate the response
answer = llm.generate(system_prompt, user_prompt)

print("\nQwen Response:")
print(answer)
