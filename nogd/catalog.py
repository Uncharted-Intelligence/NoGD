"""List the Python modules distributed with NoGD."""
import ast
from pathlib import Path


def entries():
    package = Path(__file__).resolve().parent
    rows = []
    for path in sorted(package.rglob("*.py")):
        if path.name == "__init__.py":
            continue
        doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
        rows.append({"path": path.relative_to(package.parent).as_posix(),
                     "purpose": doc.split("\n", 1)[0]})
    return rows


def markdown():
    return "\n".join(["# Package modules", "", *(
        f"- `{row['path']}` {row['purpose']}" for row in entries()
    )]) + "\n"


if __name__ == "__main__":
    print(markdown(), end="")
