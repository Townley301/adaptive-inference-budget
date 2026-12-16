"""Answer parsers.

The integer parser is a verbatim port of the package file ``math_parser.txt``
(``extract_answer``), so grading matches the reference definition exactly.
The letter parser implements task B's grading rule.
"""
from __future__ import annotations

import re

# --- integer grading (verbatim semantics of math_parser.txt) -----------------
FINAL = re.compile(r"^\s*\**\s*FINAL(?:\s+ANSWER)?\s*:\s*\**\s*([+-]?\d+)\s*\**\.?\s*$", re.I | re.M)
BOXED = re.compile(r"\\boxed\{\s*([+-]?\d+)\s*\}")
EQUATION = re.compile(r"[0-9\s+\-−×*÷/().^=]+?=\s*([+-]?\d+)\.?")


def extract_answer(content: str, finish: str | None):
    """Return int or None, following math_parser.txt line by line."""
    marked = FINAL.findall(content)
    if marked:
        return int(marked[-1])
    if finish == "stop":
        text = content.strip()
        bare = re.fullmatch(r"[+-]?\d+", text)
        if bare:
            return int(bare.group(0))
        boxed = BOXED.findall(text[-240:])
        if boxed:
            return int(boxed[-1])
        equation = EQUATION.fullmatch(text.splitlines()[-1]) if text else None
        if equation:
            return int(equation.group(1))
    return None


# --- letter grading (task B) -------------------------------------------------
# "last valid standalone FINAL line"; bold/markdown decoration tolerated, but the
# line must carry exactly one letter and nothing else.
LETTER_FINAL = re.compile(
    r"^[ \t>*_#`~\-]*\**\s*FINAL(?:\s+ANSWER)?\s*:\s*\**\s*[\(\[]?([A-Za-z])[\)\]]?\**\.?[ \t]*$",
    re.I | re.M,
)


def extract_letter(content: str, finish: str | None, valid: str | list[str]):
    valid_set = {v.upper() for v in valid}
    letters = [m.upper() for m in LETTER_FINAL.findall(content) if m.upper() in valid_set]
    if letters:
        return letters[-1]
    if finish == "stop":
        text = content.strip().strip("*._`[]() \t\r\n")
        if len(text) == 1 and text.upper() in valid_set:
            return text.upper()
    return None


def first_answer_status(finish_reason: str | None, parsed, cap: int, out_tokens: int | None) -> str:
    """truncated = stopped for length; otherwise parsed / unparsed."""
    if finish_reason == "length":
        return "truncated"
    return "parsed" if parsed is not None else "unparsed"
