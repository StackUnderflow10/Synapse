
from app.ingestion.chunker import PaperChunker

# A legitimate research sentence repeated twice, with extraction tokens.
# The cleaner should NOT delete legitimate repeated prose.
test_cases = [
    {
        "name": "Repeated legitimate research prose",
        "input": (
            "The model uses the same objective function for training. <EOS> "
            "The model uses the same objective function for training. <EOS>"
        ),
        "expected": (
            "The model uses the same objective function for training. <EOS> "
            "The model uses the same objective function for training. <EOS>"
        ),
    },
    {
        "name": "Repeated figure-axis extraction noise",
        "input": (
            "It is in this spirit that a majority of American governments "
            "have passed new laws since 2009 making the registration or voting "
            "process more difficult . <EOS> "
            "It is in this spirit that a majority of American governments "
            "have passed new laws since 2009 making the registration or voting "
            "process more difficult . <EOS>"
        ),
        "expected": None,  # Inspect whether the repeated text is removed.
    },
    {
        "name": "Meaningful adjacent special tokens",
        "input": "The tokenizer uses <pad> <pad> as special markers.",
        "expected": "The tokenizer uses <pad> <pad> as special markers.",
    },
    {
        "name": "Single EOS at sentence end",
        "input": "The decoder emits <EOS>",
        "expected": "The decoder emits <EOS>",
    },
]

all_passed = True

for case in test_cases:
    original = case["input"]
    cleaned = PaperChunker.clean_extraction_noise(original)
    second_pass = PaperChunker.clean_extraction_noise(cleaned)

    idempotent = cleaned == second_pass
    expected = case["expected"]

    if expected is None:
        result = "INSPECT"
        passed = idempotent
    else:
        passed = cleaned == expected and idempotent
        result = "PASS" if passed else "FAIL"

    all_passed = all_passed and passed

    print(f"\n--- {case['name']} ---")
    print(f"Original:   {original!r}")
    print(f"Cleaned:    {cleaned!r}")
    print(f"Idempotent: {idempotent}")
    print(f"Result:     {result}")





# --------------------------------------------------
# SECTION ISOLATION TEST
# --------------------------------------------------

text = (
    "It is in this spirit that a majority of American governments "
    "have passed new laws since 2009 making the registration or voting "
    "process more difficult . <EOS> <pad> "
    "It is in this spirit that a majority of American governments "
    "have passed new laws since 2009 making the registration or voting "
    "process more difficult . <EOS> <pad> "
    "Figure 3: An example of the attention mechanism."
)

# Test 1: Figure section
figure_result = PaperChunker.clean_extraction_noise(
    text, section_name="attention_visualizations"
)

# Test 2: Ordinary research section
body_result = PaperChunker.clean_extraction_noise(
    text, section_name="introduction"
)

print("\n--- SECTION ISOLATION TEST ---")
print("Figure section:", repr(figure_result))
print("Introduction:", repr(body_result))

assert "Figure 3:" in figure_result
assert "<EOS>" not in figure_result
assert text == body_result

print("Section isolation: PASS")



axis_text = (
    "It is in this spirit that a majority of American governments "
    "have passed new laws since 2009 making the registration or voting "
    "process more difficult . <EOS> <pad> "
    "It is in this spirit that a majority of American governments "
    "have passed new laws since 2009 making the registration or voting "
    "process more difficult . <EOS> <pad> "
    "Figure 3: An example of the attention mechanism."
)

cleaned = PaperChunker.clean_extraction_noise(
    axis_text,
    section_name="attention_visualizations",
)

assert "Figure 3:" in cleaned
assert "making the registration or voting process more difficult" not in cleaned
assert "<EOS>" not in cleaned
assert "<pad>" not in cleaned
assert PaperChunker.clean_extraction_noise(
    cleaned, section_name="attention_visualizations"
) == cleaned

print("Actual Figure 3 pattern: PASS")


print("\nOverall:", "PASS" if all_passed else "FAIL")