"""Verify that contributor conventions catch regressions rather than merely decorative markers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

VALID_TEST = '''"""Exercise a small synthetic operation."""


def test_increment(value: int) -> None:
    """Verify the observed value matches the expected increment."""
    # Arrange
    expected = value + 1
    # Act
    actual = value + 1
    # Assert
    assert actual == expected
'''


@pytest.fixture
def conventions_checker() -> ModuleType:
    """Load the repository checker without shadowing the installed packaging library."""
    path = Path(__file__).resolve().parents[1] / "packaging/check_conventions.py"
    spec = importlib.util.spec_from_file_location("focal_conventions_checker", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("source", "expected_error"),
    [
        (VALID_TEST, None),
        (
            VALID_TEST.replace(
                '    """Verify the observed value matches the expected increment."""\n', ""
            ),
            "document test_increment",
        ),
        (VALID_TEST.replace(" -> None", ""), "annotate return value"),
        (VALID_TEST.replace("value: int", "value"), "annotate test_increment.value"),
        (VALID_TEST.replace("# Act", "# Exercise"), "add an Act phase"),
        (
            VALID_TEST.replace(
                "    # Act\n    actual = value + 1", "    actual = value + 1\n    # Act"
            ),
            "put the operation inside the Act phase",
        ),
        (
            VALID_TEST.replace(
                "    # Arrange",
                "    def helper(argument):\n        return argument\n\n    # Arrange",
            ),
            "document helper",
        ),
    ],
)
def test_convention_checker_rejects_missing_contracts(
    tmp_path: Path, conventions_checker: ModuleType, source: str, expected_error: str | None
) -> None:
    """Verify documentation, annotations, and meaningful Act blocks are enforced together."""
    # Arrange
    path = tmp_path / "scenario.py"
    path.write_text(source)

    # Act
    errors: list[str] = conventions_checker.check_file(path)

    # Assert
    if expected_error is None:
        assert errors == []
    else:
        assert any(expected_error in error for error in errors)


def test_exception_context_can_combine_act_and_assert(
    tmp_path: Path, conventions_checker: ModuleType
) -> None:
    """Verify an expected exception context is a valid combined Act/Assert phase."""
    # Arrange
    path = tmp_path / "exception_scenario.py"
    path.write_text('''"""Check expected failures."""
import pytest


def test_failure() -> None:
    """Verify the synthetic operation raises its expected exception."""
    # Arrange
    message = "synthetic failure"
    # Act / Assert
    with pytest.raises(ValueError):
        raise ValueError(message)
''')

    # Act
    errors: list[str] = conventions_checker.check_file(path)

    # Assert
    assert errors == []


def test_nested_helper_phases_do_not_satisfy_parent_test(
    tmp_path: Path, conventions_checker: ModuleType
) -> None:
    """Verify a helper's AAA comments cannot conceal the parent test's missing Act phase."""
    # Arrange
    path = tmp_path / "nested_scenario.py"
    source = VALID_TEST.replace("# Act", "# Exercise")
    helper = '''    def helper(argument: int) -> int:
        """Return a checked synthetic value."""
        # Arrange
        expected = argument
        # Act
        result = argument
        # Assert
        assert result == expected
        return result

'''
    path.write_text(source.replace("    # Arrange", helper + "    # Arrange", 1))

    # Act
    errors: list[str] = conventions_checker.check_file(path)

    # Assert
    assert any("add an Act phase to test_increment" in error for error in errors)
