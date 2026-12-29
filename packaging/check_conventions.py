"""Enforce documentation, signature annotations, and explicit AAA phases in Python sources."""

from __future__ import annotations

import argparse
import ast
import io
import re
import tokenize
from collections.abc import Iterable
from pathlib import Path

DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
PHASE = re.compile(r"#\s*(Arrange|Act\s*/\s*Assert|Act|Assert|Cleanup)\b")


def python_files(paths: Iterable[Path]) -> list[Path]:
    """Discover maintained Python files without traversing generated build environments."""
    return sorted(
        {
            file
            for path in paths
            for file in ([path] if path.is_file() else path.rglob("*.py"))
            if file.suffix == ".py" and "__pycache__" not in file.parts
        }
    )


def check_file(path: Path) -> list[str]:
    """Return actionable violations for undocumented definitions, missing types, and AAA phases."""
    source = path.read_text()
    tree = ast.parse(source, filename=str(path))
    errors: list[str] = []
    comments = [
        token
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
    ]
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, *DEFINITIONS)) and not ast.get_docstring(
            node
        ):
            errors.append(
                f"{path}:{getattr(node, 'lineno', 1)}: document {getattr(node, 'name', 'module')}"
            )
        if not isinstance(node, DEFINITIONS):
            continue
        arguments = (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            *([node.args.vararg] if node.args.vararg else []),
            *([node.args.kwarg] if node.args.kwarg else []),
        )
        for argument in arguments:
            if argument.arg not in {"self", "cls"} and argument.annotation is None:
                errors.append(f"{path}:{node.lineno}: annotate {node.name}.{argument.arg}")
        if node.returns is None:
            errors.append(f"{path}:{node.lineno}: annotate return value of {node.name}")
        if not node.name.startswith("test_"):
            continue
        nested_ranges = [
            (child.lineno, child.end_lineno or child.lineno)
            for child in ast.walk(node)
            if child is not node and isinstance(child, (*DEFINITIONS, ast.ClassDef))
        ]
        phases = [
            (token.start[0], match.group(1))
            for token in comments
            if node.lineno <= token.start[0] <= (node.end_lineno or node.lineno)
            and not any(start <= token.start[0] <= end for start, end in nested_ranges)
            and (match := PHASE.match(token.string))
        ]
        states = [phase for _, phase in phases]
        if not states or states[0] != "Arrange":
            errors.append(f"{path}:{node.lineno}: start {node.name} with an Arrange phase")
        if not any(phase.startswith("Act") for phase in states):
            errors.append(f"{path}:{node.lineno}: add an Act phase to {node.name}")
        if not any("Assert" in phase for phase in states):
            errors.append(f"{path}:{node.lineno}: add an Assert phase to {node.name}")
        action_seen = False
        for (line, phase), following in zip(
            phases, [*phases[1:], ((node.end_lineno or 0) + 1, "End")], strict=True
        ):
            if phase == "Arrange":
                action_seen = False
            elif phase.startswith("Act"):
                action_seen = True
            elif phase == "Assert" and not action_seen:
                errors.append(f"{path}:{line}: place Act before Assert in {node.name}")
            if phase == "Act":
                code = source.splitlines()[line : following[0] - 1]
                if not any(text.strip() and not text.lstrip().startswith("#") for text in code):
                    errors.append(
                        f"{path}:{line}: put the operation inside the Act phase of {node.name}"
                    )
    return errors


def main() -> int:
    """Check maintained project paths and exit unsuccessfully when a convention regresses."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", nargs="*", type=Path, default=[Path("src"), Path("tests"), Path("packaging")]
    )
    args = parser.parse_args()
    files = python_files(args.paths)
    errors = [error for path in files for error in check_file(path)]
    if errors:
        print("\n".join(errors))
        return 1
    print(f"Documentation, type signatures and AAA phases verified in {len(files)} Python files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
