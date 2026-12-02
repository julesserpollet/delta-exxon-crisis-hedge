"""Where the dev scripts find the note (development only).

The note, its PDF and data.csv sit in the repository root.
"""
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
NAME = "FM442_A1"
DIR = ROOT
QMD = os.path.join(ROOT, f"{NAME}.qmd")
PDF = QMD[:-4] + ".pdf"
CSV = os.path.join(ROOT, "data.csv")
with open(QMD, encoding="utf-8") as handle:
    AUTHOR = re.search(r'^author: "(.*)"$', handle.read(), flags=re.M).group(1)
