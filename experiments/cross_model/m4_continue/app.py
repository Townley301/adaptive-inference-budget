import re
from urllib.request import HTTPRedirectHandler
FINAL = re.compile(r"^\s*\**\s*FINAL(?:\s+ANSWER)?\s*:\s*\**\s*([+-]?\d+)\s*\**\.?\s*$", re.I | re.M)
BOXED = re.compile(r"\\boxed\{\s*([+-]?\d+)\s*\}")
EQUATION = re.compile(r"[0-9\s+\-−×*÷/().^=]+?=\s*([+-]?\d+)\.?")
def extract_answer(content, finish):
    marked = FINAL.findall(content)
    if marked:
        return int(marked[-1])
    if finish == "stop":
        text = content.strip()
        bare = re.fullmatch(r"[+-]?\d+", text)
        if bare:
            return int(bare[0])
        boxed = BOXED.findall(text[-240:])
        if boxed:
            return int(boxed[-1])
        equation = EQUATION.fullmatch(text.splitlines()[-1]) if text else None
        if equation:
            return int(equation[1])
    return None


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def first_state(attempt):
    if attempt["finish"] == "length":
        return "truncated"
    if attempt["finish"] != "stop":
        raise RuntimeError("有首答因非正常状态中止，无法按预设三类归类，请重新运行。")
    return "unparsed" if attempt["answer"] is None else "parsed"
