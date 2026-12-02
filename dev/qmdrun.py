"""Run the python chunks of the submitted qmd in one namespace (development only).

Usage: python dev/qmdrun.py "expression" ["expression" ...]
Each expression is evaluated in the namespace left by the chunks and printed.
Never run this where EODHD_TOKEN is set unless data.csv is missing on purpose.
"""
import contextlib
import io
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pkg  # noqa: E402

QMD = pkg.QMD
CHUNK = re.compile(r"```\{python\}\n(.*?)\n```", flags=re.S)


def run(qmd=QMD):
    """Execute every python chunk of the qmd in order; return the shared namespace."""
    qmd = os.path.abspath(qmd)
    os.chdir(os.path.dirname(qmd))
    plt.show = lambda *args, **kwargs: None
    namespace = {"__name__": "__qmd__"}
    with open(qmd, encoding="utf-8") as handle:
        chunks = CHUNK.findall(handle.read())
    for i, code in enumerate(chunks):
        with contextlib.redirect_stdout(io.StringIO()):      # the chunks print the data checks and the tables
            exec(compile(code, f"chunk{i}", "exec"), namespace)
    return namespace


if __name__ == "__main__":
    ns = run()
    for expression in sys.argv[1:]:
        print(f"{expression} =>")
        print(eval(expression, ns))
