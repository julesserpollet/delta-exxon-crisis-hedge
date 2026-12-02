"""Export the Python code of the submitted qmd as a plain .py file (development only, NOT submitted).

Usage: python dev/qmd_to_py.py            (writes FM442_A1.py in the repository root)
Writes FM442_A1.py next to the qmd and prints its path.

The qmd stays the master. Its chunks are copied verbatim and in order; only the Quarto chunk options (#| ...) are
dropped, and the label and caption of a figure become one comment line. The tables and the references are printed by
the chunks themselves (print is what a .py file uses, as in Seminar 1), and the numbers quoted by the text of the
note (its `{python} ...` expressions) are printed at the end.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pkg  # noqa: E402

CHUNK = re.compile(r"```\{python\}\n(.*?)\n```", flags=re.S)
INLINE = re.compile(r"`\{python\} ([^`]+)`")
OPTION = re.compile(r"^#\| ([\w-]+): ?(.*)$")
LEDGER_WIDTH = 26

HEADER = """\
# {author}
#
# Python code of the note. The qmd file of the same name holds this code, chunk by chunk, together with the text,
# and produces the PDF; here the tables are printed instead of typeset.
# Run it from the folder that contains data.csv:  python FM442_A1.py
# It reads data.csv (and downloads from EODHD only if data.csv is missing, in which case the access key must be put
# in TOKEN), prints the data checks and the tables, shows the two figures and finally prints every number that the
# text of the note quotes.
# Libraries: the four of Seminar 1 (numpy, pandas, matplotlib, eodhd).
"""


def convert_chunk(chunk):
    lines = chunk.split("\n")
    options = {m.group(1): m.group(2).strip().strip('"') for m in map(OPTION.match, lines) if m}
    code = "\n".join(line for line in lines if not line.startswith("#|"))
    caption = f"# {options['label']}: {options['fig-cap']}\n" if "fig-cap" in options else ""
    return caption + code


def inline_expressions(text):
    """The `{python} ...` expressions of the text of the note, once each, in order of appearance."""
    prose = CHUNK.sub("", text)
    return list(dict.fromkeys(INLINE.findall(prose)))


def ledger(expressions):
    items = "".join(f"    {expression!r},\n" for expression in expressions)
    return (f"# ---- Numbers quoted in the text of the note (its inline expressions, in order of appearance) -----\n"
            f"for expression in [\n{items}]:\n"
            f"    print(f\"{{expression:<{LEDGER_WIDTH}}} {{eval(expression)}}\")\n")


def export_text(qmd=pkg.QMD, author=pkg.AUTHOR):
    """The .py file for a qmd, as a string (compiles, or raises)."""
    with open(qmd, encoding="utf-8") as handle:
        text = handle.read()
    chunks = [convert_chunk(chunk) for chunk in CHUNK.findall(text)]
    source = HEADER.format(author=author) + "\n" + "\n\n".join(chunks) + "\n\n" + ledger(inline_expressions(text))
    compile(source, "export", "exec")
    return source


def export_path():
    return os.path.join(pkg.ROOT, f"{pkg.NAME}.py")


if __name__ == "__main__":
    path = export_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(export_text())
    print(path)
