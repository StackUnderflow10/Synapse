
from app.retrieval.retriever import PaperRetriever

retriever = PaperRetriever()

question = (
    "What is the main contribution of the "
    "Attention Is All You Need paper?"
)

results = retriever.retrieve(question, top_k=10)

for index, result in enumerate(results, start=1):

    metadata = result["metadata"]

    print("\n" + "=" * 70)
    print(f"RESULT {index}")
    print("=" * 70)

    print(f"Paper ID : {metadata['paper_id']}")
    print(f"Section  : {metadata['section']}")
    print(f"Page     : {metadata['page']}")
    print(f"Distance : {result['distance']}")

    print("\nRetrieved text:")
    print(result["text"])
