import re


def count_keyword_hits(keywords: list[str], text: str) -> int:
    """Count keywords present in text. A match must start a word, so 'Udio' is not found in 'audio'."""
    return sum(
        1 for kw in keywords
        if re.search(rf"(?<![A-Za-z]){re.escape(kw)}", text, re.IGNORECASE)
    )
