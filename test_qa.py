
from app.generation.qa import ResearchQA

# Initialize the research QA pipeline
qa = ResearchQA()

# Ask a question about the ingested paper
question = "What is the main contribution of the Attention Is All You Need paper?"

# Generate an answer
result = qa.answer(question)

print("\n========== SYNAPSE ANSWER ==========\n")
print(result["answer"])

print("\n========== RETRIEVED CITATIONS ==========\n")

for citation in result["citations"]:
    print(
        f"Paper: {citation['paper_id']} | "
        f"Section: {citation['section']} | "
        f"Page: {citation['page']}"
    )
