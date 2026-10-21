# src/pipeline/token_check.py
"""
Cross-check of the extracted record against what was read from the document.

Source tokens are the words the OCR read from the page, top to bottom.
A source token is "reflected" when the same word appears in the extracted
record (patient, doctor, diagnosis, medicines, ...). Counting is per
occurrence: a word that appears twice on the page needs two matches.

    lost tokens  = source tokens - reflected tokens
    loss %       = lost / source * 100

Words in the record that appear nowhere on the page (e.g. "Male" written
as "M", or a value added by an AI model) are listed once each as
`not_in_document`.
Field labels such as "Patient Name:" count as lost: they become field
names, not values.
"""

import re
from collections import Counter
from typing import Any, Dict, Iterable, List

# Trim punctuation at the ends of a word but keep it inside ("1-0-1",
# "24/09/2025", "500mg"); keep a trailing % ("5%")
_EDGES = re.compile(r"^[^\w]+|[^\w%]+$")

# Long word lists are capped in the response
MAX_LISTED = 200


# OCR often fuses words the record keeps apart ("Dr.Lee", "Age/Sex:60/F"),
# so split on "/", ":" and a full stop between letters as well as spaces.
# Both sides use the same rule, so dates ("24/09/2025") split the same way.
_SPLIT = re.compile(r"[\s/:]+|(?<=[A-Za-z])\.(?=[A-Za-z])")


def tokenize(text: str) -> List[str]:
    tokens = []
    for word in _SPLIT.split(text or ""):
        word = _EDGES.sub("", word).lower()
        if word:
            tokens.append(word)
    return tokens


def _record_values(record: Dict[str, Any]) -> Iterable[str]:
    for key, value in (record or {}).items():
        if key == "medicines":
            for med in value or []:
                if isinstance(med, dict):
                    for field in ("name", "dosage", "frequency", "duration"):
                        if med.get(field):
                            yield str(med[field])
        elif key == "vitals":
            for v in (value or {}).values():
                if v:
                    yield str(v)
        elif isinstance(value, list):
            yield from (str(v) for v in value if v)
        elif value:
            yield str(value)


def token_check(source_text: str, record: Dict[str, Any]) -> Dict[str, Any]:
    source = tokenize(source_text)
    output = tokenize(" ".join(_record_values(record)))

    available = Counter(output)
    lost: List[str] = []
    for token in source:   # reading order, so the list follows the page
        if available[token] > 0:
            available[token] -= 1
        else:
            lost.append(token)

    # Words the page doesn't contain at all; a word the record merely repeats
    # (e.g. the doctor's name in two fields) is still on the page
    on_page = set(source)
    not_in_document = [t for t in dict.fromkeys(output) if t not in on_page]
    reflected = len(source) - len(lost)
    return {
        "source_tokens": len(source),
        "output_tokens": len(output),
        "reflected_tokens": reflected,
        "lost_tokens": len(lost),
        "loss_pct": round(100 * len(lost) / len(source), 1) if source else 0.0,
        "lost": lost[:MAX_LISTED],
        "not_in_document": not_in_document[:MAX_LISTED],
        "not_in_document_count": len(not_in_document),
    }
