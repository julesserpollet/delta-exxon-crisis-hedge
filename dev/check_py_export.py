"""Check the .py export of the qmd (development only, NOT submitted).

Usage: python dev/check_py_export.py      (checks FM442_A1.py in the repository root)
The export on disk must be current, import only the four libraries of Seminar 1, contain no personal path, run from
its own folder (with data.csv beside it) without a token, print the tables and print every number that the text quotes
with the value the qmd gives. Set TMPDIR to choose where the clean-room copy is made.
"""
import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pkg  # noqa: E402
import qmd_to_py  # noqa: E402
import qmdrun  # noqa: E402

ALLOWED_IMPORTS = {"numpy", "pandas", "matplotlib", "eodhd"}               # Seminar 1: "This one uses four"
PERSONAL = ("/users/", "jules", "serpollet", "desktop")
RUN_TIMEOUT_SECONDS = 600

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS" if ok else "FAIL"), name, detail)


def imported_modules(tree):
    plain = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    from_ = {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    return plain | from_


def run_clean_room(path):
    """Run the export in an empty folder holding only the script and data.csv, with no token; return the process."""
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(path, tmp)
        shutil.copy(pkg.CSV, tmp)
        env = {k: v for k, v in os.environ.items() if k != "EODHD_TOKEN"}
        env["MPLBACKEND"] = "Agg"
        return subprocess.run([sys.executable, os.path.basename(path)], cwd=tmp, env=env, capture_output=True,
                              text=True, timeout=RUN_TIMEOUT_SECONDS)


def main():
    path = qmd_to_py.export_path()
    check("export exists", os.path.exists(path), os.path.relpath(path, pkg.ROOT))
    with open(path, encoding="utf-8") as handle:
        on_disk = handle.read()
    check("export on disk is current (equals a fresh export of the qmd)", on_disk == qmd_to_py.export_text())

    modules = imported_modules(ast.parse(on_disk))
    check("imports only the four libraries of Seminar 1", modules == ALLOWED_IMPORTS, sorted(modules))
    check("no IPython, Markdown or Quarto chunk option left", not re.search(r"IPython|Markdown\(|^#\|", on_disk, flags=re.M))
    check("no personal name or path", not any(p in on_disk.lower() for p in PERSONAL))
    check("note title in the header", f"# {pkg.AUTHOR}" in on_disk)

    process = run_clean_room(path)
    check("runs from its own folder without a token", process.returncode == 0,
          "" if process.returncode == 0 else process.stderr[-400:])
    out = process.stdout
    # stderr is only checked for errors: under the headless backend matplotlib warns that plt.show() cannot show a
    # figure, quoting the path of the clean-room copy.
    check("no traceback in the output, no personal path in what the script prints",
          "Traceback" not in out + process.stderr and not any(p in out.lower() for p in PERSONAL))

    with open(pkg.QMD, encoding="utf-8") as handle:
        qmd_text = handle.read()
    n_tables = len(re.findall(r"\{#tbl-[\w-]+\}", qmd_text))
    check("prints every table of the note", len(re.findall(r"\{#tbl-[\w-]+\}", out)) == n_tables, f"{n_tables} tables")

    namespace = qmdrun.run()
    expressions = qmd_to_py.inline_expressions(qmd_text)
    wrong = [e for e in expressions if f"{e:<{qmd_to_py.LEDGER_WIDTH}} {eval(e, namespace)}" not in out.split("\n")]
    check("prints every inline number of the text, equal to the qmd's value", not wrong,
          f"{len(expressions)} expressions" if not wrong else f"differ or missing: {wrong[:3]}")

    print(f"{sum(results)}/{len(results)} checks pass ({pkg.NAME})")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
