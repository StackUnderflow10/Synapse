import re

from app.config import CHUNK_SIZE, CHUNK_OVERLAP


class PaperChunker:

    @staticmethod
    def clean_extraction_noise(text: str, section_name: str | None = None) -> str:
        """
        Remove figure-axis extraction noise (<EOS> <pad> sequences immediately
        preceding a Figure caption) and trailing post-caption <EOS>/<pad>
        artifacts, while preserving legitimate research prose and repeated text.
        """
        if section_name not in (None, "attention_visualizations", "appendix"):
            return text

        if "<EOS>" not in text and "<pad>" not in text:
            return text

        original = text

        # 1. Remove figure-axis extraction blocks when the repeated <EOS> <pad>+
        #    block occurs at the start of the text immediately before a "Figure N:" caption.
        text = re.sub(
            r"^(.{10,}?)\s*<EOS>(?:\s+<pad>)+"
            r"(?:\s*\1\s*<EOS>(?:\s+<pad>)+)+(?=\s*Figure\s+\d+:)",
            "",
            text,
        )

        # 2. Remove trailing <EOS> <pad>... / <pad> <pad>... only after terminal
        #    punctuation at the end of text or immediately before a Figure/Table caption.
        text = re.sub(
            r"(?<=[.!?])\s*(?:<EOS>\s+<pad>|<pad>\s+<pad>)(?:\s*(?:<EOS>|<pad>))*"
            r"(?=\s*(?:$|Figure\s+\d+:|Table\s+\d+:))",
            " ",
            text,
        )

        if text == original:
            return original

        return re.sub(r"\s+", " ", text).strip()

    def chunk_text(self, text):

        words = text.split()

        chunks = []

        start = 0

        while start < len(words):

            end = min(start + CHUNK_SIZE, len(words))

            chunk = " ".join(words[start:end])

            chunks.append(chunk)

            if end == len(words):
                break

            start = end - CHUNK_OVERLAP

        return chunks

    
    
    def create_chunks(self, paper_id, sections):

        all_chunks = []

        # Global counter ensures unique IDs across the paper
        global_chunk_index = 0

        for section in sections:

            section_name = section["section"]
            text = self.clean_extraction_noise(
                section["content"],
                section_name=section_name,
            )

            chunks = self.chunk_text(text)

            for local_index, chunk in enumerate(chunks):

                # Skip chunks that contain too little text to be useful.
                if len(chunk.strip()) < 20:
                    continue

                # Add section context to the text used for embedding.
                contextualized_text = (
                    f"Section: {section_name}\n\n{chunk}"
                )

                all_chunks.append({

                    "chunk_id": (
                        f"{paper_id}_chunk_{global_chunk_index}"
                    ),

                    "paper_id": paper_id,

                    "section": section_name,

                    "page": section["page"],

                    "chunk_index": local_index,

                    "text": contextualized_text

                })

                global_chunk_index += 1


        return all_chunks
