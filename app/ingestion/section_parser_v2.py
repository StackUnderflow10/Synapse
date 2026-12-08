"""
Experimental V2 Section Parser (app/ingestion/section_parser_v2.py).

Addresses hierarchical decimal headings, split number/title PDF lines,
context-gated appendix vs. references classification, full hierarchy stack
tracking, and NFKC-normalized slugs without modifying production SectionParser.
"""
import re
import unicodedata


class SectionParserV2:
    """Hierarchical section and appendix parser for research-paper PDF items."""

    KNOWN_HEADINGS = {
        "abstract": "abstract",
        "introduction": "introduction",
        "related work": "related_work",
        "background": "background",
        "method": "methods",
        "methods": "methods",
        "methodology": "methods",
        "model architecture": "model_architecture",
        "why self-attention": "why_self_attention",
        "experiments": "experiments",
        "experimental setup": "experimental_setup",
        "results": "results",
        "discussion": "discussion",
        "conclusion": "conclusion",
        "conclusions": "conclusion",
        "limitations": "limitations",
        "broader impact": "broader_impact",
        "impact statement": "impact_statement",
        "references": "references",
        "acknowledgements": "acknowledgements",
        "acknowledgments": "acknowledgements",
        "training": "training",
        "attention visualizations": "attention_visualizations",
        "appendix": "appendix",
    }

    _POST_BODY_SECTIONS = frozenset({
        "conclusion",
        "limitations",
        "broader_impact",
        "impact_statement",
        "acknowledgements",
        "references",
        "appendix",
    })

    _STANDALONE_NUM_RE = re.compile(r"^(\d+(?:\.\d+)*\.?|[A-Z](?:\.\d+)*\.?)$")
    _APPENDIX_EXPLICIT_RE = re.compile(
        r"^appendix(?:\s+([A-Z](?:\.\d+)*))?(?:\s*[:.\-]\s*(.+))?$",
        re.IGNORECASE,
    )
    _APPENDIX_LETTERED_RE = re.compile(
        r"^([A-Z])(?:\.(\d+(?:\.\d+)*))?\.?\s+([A-Za-z].+)$"
    )
    _NUMERIC_HEADING_RE = re.compile(
        r"^(\d+(?:\.\d+)*)\.?\s+([A-Za-z].+)$"
    )

    @staticmethod
    def _slugify(text: str) -> str:
        nfkc = unicodedata.normalize("NFKC", text)
        return re.sub(r"[^a-z0-9]+", "_", nfkc.lower()).strip("_")

    @staticmethod
    def _is_heading_style(item: dict) -> bool:
        return bool(item.get("bold", False) or item.get("font_size", 0) >= 11.5)

    @staticmethod
    def _looks_like_heading_title(title: str) -> bool:
        if not title or len(title) > 80:
            return False
        words = title.split()
        if len(words) > 12:
            return False
        if re.search(r"[.!?]\s+\S", title):
            return False
        if title.endswith((".", "?", "!")):
            return False
        return True

    def _merge_split_heading_items(self, items: list[dict]) -> list[dict]:
        """Merge split PDF lines where a section number/letter precedes its title."""
        merged: list[dict] = []
        i = 0
        while i < len(items):
            curr = items[i]
            text = re.sub(r"\s+", " ", curr["text"].strip())
            if (
                i + 1 < len(items)
                and self._is_heading_style(curr)
                and self._STANDALONE_NUM_RE.match(text)
            ):
                nxt = items[i + 1]
                nxt_text = re.sub(r"\s+", " ", nxt["text"].strip())
                if (
                    self._is_heading_style(nxt)
                    and nxt_text
                    and nxt_text[0].isalpha()
                    and self._looks_like_heading_title(nxt_text)
                ):
                    merged.append({
                        "text": f"{text} {nxt_text}",
                        "font_size": max(curr.get("font_size", 0), nxt.get("font_size", 0)),
                        "bold": bool(curr.get("bold", False) or nxt.get("bold", False)),
                    })
                    i += 2
                    continue
            merged.append(curr)
            i += 1
        return merged

    def detect_section_info(
        self,
        item: dict,
        allow_lettered_appendix: bool = False,
        in_appendix: bool = False,
    ) -> dict | None:
        """
        Detect a section, subsection, or appendix heading from a parsed PDF item.
        Lettered appendix headings without the word 'Appendix' (e.g. 'A Other Implementations')
        are only accepted when allow_lettered_appendix or in_appendix is True.
        """
        raw_text = re.sub(r"\s+", " ", item["text"].strip())
        if not raw_text:
            return None

        normalized = unicodedata.normalize("NFKC", raw_text).lower().rstrip(" .:")

        # 1. Exact known unnumbered headings
        if normalized in self.KNOWN_HEADINGS:
            slug = self.KNOWN_HEADINGS[normalized]
            is_app = slug == "appendix"
            return {
                "section": slug,
                "subsection": None,
                "heading": raw_text,
                "level": 1,
                "is_appendix": is_app,
            }

        if not self._is_heading_style(item):
            return None

        # 2. Explicit "Appendix ..." headings (e.g. "Appendix A", "Appendix A: Additional Results")
        app_match = self._APPENDIX_EXPLICIT_RE.match(raw_text)
        if app_match:
            sub_id = app_match.group(1)
            sub_title = (app_match.group(2) or "").strip()
            if not sub_title or self._looks_like_heading_title(sub_title):
                parts = ["appendix"]
                if sub_id:
                    parts.append(self._slugify(sub_id))
                if sub_title:
                    parts.append(self._slugify(sub_title))
                sub_slug = "_".join(p for p in parts if p)
                # "Appendix A" is top-level (1) unless it has a decimal sub-index like "Appendix A.1"
                level = 1 + (sub_id.count(".") if sub_id else 0)
                return {
                    "section": "appendix",
                    "subsection": sub_slug if (sub_id or sub_title) else None,
                    "heading": raw_text,
                    "level": level,
                    "is_appendix": True,
                }

        # 3. Lettered appendix headings (e.g. "A Other Implementations", "A.1 Additional Experiments")
        let_match = self._APPENDIX_LETTERED_RE.match(raw_text)
        if let_match and (allow_lettered_appendix or in_appendix):
            letter = let_match.group(1)
            sub_nums = let_match.group(2)
            title = let_match.group(3).strip()
            if self._looks_like_heading_title(title):
                prefix = f"{letter}.{sub_nums}" if sub_nums else letter
                sub_slug = self._slugify(f"{prefix} {title}")
                level = 1 + (len(sub_nums.split(".")) if sub_nums else 0)
                return {
                    "section": "appendix",
                    "subsection": sub_slug,
                    "heading": raw_text,
                    "level": level,
                    "is_appendix": True,
                }

        # 4. Numbered top-level and hierarchical decimal headings (4, 4.1, 5.2.1)
        num_match = self._NUMERIC_HEADING_RE.match(raw_text)
        if num_match:
            num_str = num_match.group(1)
            title = num_match.group(2).strip()
            if self._looks_like_heading_title(title):
                parts = num_str.split(".")
                level = len(parts)
                title_norm = unicodedata.normalize("NFKC", title).lower().rstrip(" .:")
                if level == 1:
                    sec_slug = self.KNOWN_HEADINGS.get(title_norm) or self._slugify(title)
                    return {
                        "section": sec_slug,
                        "subsection": None,
                        "heading": raw_text,
                        "level": 1,
                        "is_appendix": False,
                    }
                sub_slug = self._slugify(f"{num_str} {title}")
                return {
                    "section": None,  # Inherits active top-level section
                    "subsection": sub_slug,
                    "heading": raw_text,
                    "level": level,
                    "is_appendix": False,
                }

        return None

    def detect_section(self, item: dict) -> str | None:
        """Backward-compatible helper returning the section/subsection identifier."""
        info = self.detect_section_info(item)
        if info is None:
            return None
        return info["subsection"] or info["section"]

    def organize(self, pages: list[dict]) -> list[dict]:
        """Organize parsed PDF pages into hierarchical section/subsection blocks."""
        sections: list[dict] = []
        current_section = "front_matter"
        current_subsection: str | None = None
        current_heading: str | None = None
        current_level = 0
        hierarchy_stack: list[tuple[int, str]] = []
        in_appendix = False
        allow_lettered_appendix = False

        for page in pages:
            page_num = page["page"]
            merged_items = self._merge_split_heading_items(page["content"])

            for item in merged_items:
                text = item["text"]
                info = self.detect_section_info(
                    item,
                    allow_lettered_appendix=allow_lettered_appendix,
                    in_appendix=in_appendix,
                )

                if info is not None:
                    level = info["level"]
                    heading = info["heading"]

                    if info["is_appendix"]:
                        in_appendix = True
                        allow_lettered_appendix = True
                        current_section = "appendix"
                        current_subsection = info["subsection"]
                        current_heading = heading
                        current_level = level
                        if level <= 1:
                            hierarchy_stack = [(1, heading)]
                        else:
                            # Pop same/deeper levels, keep appendix parent(s)
                            hierarchy_stack = [
                                (lvl, h) for (lvl, h) in hierarchy_stack if lvl < level
                            ]
                            if not hierarchy_stack:
                                hierarchy_stack = [(1, "Appendix")]
                            hierarchy_stack.append((level, heading))
                    elif info["section"] is not None:
                        in_appendix = False
                        current_section = info["section"]
                        current_subsection = info["subsection"]
                        current_heading = heading
                        current_level = level
                        hierarchy_stack = [(1, heading)]
                        if current_section in self._POST_BODY_SECTIONS:
                            allow_lettered_appendix = True
                    else:
                        # Decimal subsection (level >= 2) inherits top-level section
                        current_subsection = info["subsection"]
                        current_heading = heading
                        current_level = level
                        hierarchy_stack = [
                            (lvl, h) for (lvl, h) in hierarchy_stack if lvl < level
                        ]
                        if not hierarchy_stack:
                            hierarchy_stack = [(1, current_section)]
                        hierarchy_stack.append((level, heading))
                    continue

                current_hierarchy = [h for _, h in hierarchy_stack]
                if (
                    not sections
                    or sections[-1]["section"] != current_section
                    or sections[-1]["subsection"] != current_subsection
                    or sections[-1]["page"] != page_num
                ):
                    sections.append({
                        "section": current_section,
                        "subsection": current_subsection,
                        "heading": current_heading,
                        "level": current_level,
                        "hierarchy": current_hierarchy,
                        "is_appendix": in_appendix,
                        "page": page_num,
                        "content": "",
                    })

                sections[-1]["content"] += text + " "

        return sections
