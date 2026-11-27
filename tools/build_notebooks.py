"""Build notebooks/*.ipynb from the readable percent-format sources in tools/nb_src/.

Cells are separated by lines starting with '# %%'; '# %% [markdown]' starts a Markdown
cell whose lines are written as '# text'. Run:  python tools/build_notebooks.py
"""
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tools" / "nb_src"
OUT = ROOT / "notebooks"


def parse(text: str):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        body = "\n".join(buf).strip("\n")
        if kind == "md":
            body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(body))
        elif body.strip():
            cells.append(nbformat.v4.new_code_cell(body))

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("md" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    return cells


def main():
    OUT.mkdir(exist_ok=True)
    for src in sorted(SRC.glob("*.py")):
        nb = nbformat.v4.new_notebook()
        nb.cells = parse(src.read_text(encoding="utf-8"))
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (SupplyRisk 360)",
                                     "language": "python"}
        nb.metadata["language_info"] = {"name": "python"}
        nbformat.write(nb, OUT / f"{src.stem}.ipynb")
        print("built", src.stem + ".ipynb", f"({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
