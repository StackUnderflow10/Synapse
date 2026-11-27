
import pymupdf


class PDFParser:

    def parse(self, pdf_path):

        document = pymupdf.open(pdf_path)

        pages = []

        for page_number, page in enumerate(document, start=1):

            blocks = page.get_text("dict")["blocks"]

            page_text = []

            for block in blocks:

                # Ignore image blocks
                if "lines" not in block:
                    continue

                for line in block["lines"]:

                    spans = line["spans"]

                    # Combine spans into one complete line
                    text = "".join(
                        span["text"] for span in spans
                    ).strip()

                    if not text:
                        continue

                    # Preserve formatting information
                    font_size = max(
                        span["size"] for span in spans
                    )

                    bold = any(
                        bool(span["flags"] & 16)
                        for span in spans
                    )

                    page_text.append({
                        "text": text,
                        "font_size": font_size,
                        "bold": bold
                    })

            pages.append({
                "page": page_number,
                "content": page_text
            })

        document.close()

        return pages
