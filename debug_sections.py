
from scripts.ingest_paper import ingest
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.section_parser import SectionParser

# Parse the already downloaded paper
pdf_path = "data/papers/1706.03762.pdf"

pdf_parser = PDFParser()
section_parser = SectionParser()

pages = pdf_parser.parse(pdf_path)
sections = section_parser.organize(pages)

previous_section = None

for section in sections:

    current_section = section["section"]

    # Print only when the section changes
    if current_section != previous_section:

        print("\n" + "=" * 65)
        print("SECTION:", current_section)
        print("PAGE:", section["page"])
        print("=" * 65)

        previous_section = current_section

    print(section["content"][:500])
