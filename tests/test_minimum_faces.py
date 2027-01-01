"""Verify minimum faces behavior with synthetic local fixtures."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from PIL import Image
from pytestqt.qtbot import QtBot
from test_core import dataset
from test_faces import FakeProvider

from focal.ai.faces import FaceService
from focal.ai.model_catalog import ModelManager
from focal.ai.models import FaceConfig, load_config, save_config
from focal.core.scanner import scan
from focal.database.store import Setting, Store
from focal.ui.face_settings import FaceSettings
from focal.ui.people_view import PeopleView


@pytest.fixture
def groups(tmp_path: Path) -> tuple[Store, FaceService, Path]:
    """Create deterministic face groups that straddle the minimum-support threshold."""
    root = tmp_path / "photos"
    dataset(root, 5)  # Synthetic provider yields groups of two and three faces.
    store = Store(tmp_path / "db")
    scan(store, root, tmp_path / "cache", threading.Event())
    service = FaceService(store)
    service.index(FakeProvider(), threading.Event())
    service.cluster(0.7, threading.Event())
    return store, service, root


def test_default_hides_two_faces_but_keeps_three(groups: tuple[Store, FaceService, Path]) -> None:
    """Verify default hides two faces but keeps three."""

    # Arrange
    store, service, _ = groups

    # Act
    observed_load_config_1 = load_config(store)

    # Assert
    assert observed_load_config_1.minimum_faces == 3
    assert [person.count for person in service.people()] == [3]

    # Act
    small = next(person for person in service.people(include_ignored=True) if person.count == 2)

    # Assert
    assert service.faces(person_id=small.id) == []

    # Act
    review = service.faces(person_id=small.id, include_ignored=True)

    # Assert
    assert len(review) == 2
    assert all(face.auto_ignored and not face.ignored for face in review)
    assert store.count(person_id=small.id) == 0
    assert store.page(person_id=small.id) == []
    assert not service.faces(photo_id=review[0].photo_id)
    # Suppressed faces remain indexed and reviewable; originals stay in All Photos.
    assert store.count() == 5
    assert len(service.faces(include_ignored=True)) == 5


def test_setting_changes_apply_without_reprocessing(
    groups: tuple[Store, FaceService, Path],
) -> None:
    """Verify setting changes apply without reprocessing."""

    # Arrange
    store, service, _ = groups

    # Act
    save_config(store, FaceConfig(minimum_faces=2))

    # Assert
    assert sorted(person.count for person in service.people()) == [2, 3]
    assert not any(face.auto_ignored for face in service.faces())

    # Act
    save_config(store, FaceConfig(minimum_faces=4))

    # Assert
    assert not service.people()
    assert not service.faces()
    assert len(service.people(include_ignored=True)) == 2

    # Act
    save_config(store, FaceConfig(minimum_faces=1))

    # Assert
    assert len(service.faces()) == 5


def test_small_groups_can_grow_without_repeating_inference(
    groups: tuple[Store, FaceService, Path],
) -> None:
    """Verify small groups can grow without repeating inference."""

    # Arrange
    store, service, root = groups
    small = next(person for person in service.people(include_ignored=True) if person.count == 2)
    Image.new("RGB", (100, 80), (0, 80, 120)).save(root / "new-match.jpg")
    scan(store, root, root.parent / "cache", threading.Event())
    provider = FakeProvider()

    # Act
    index_result = service.index(provider, threading.Event())

    # Assert
    assert index_result == (1, 0)
    assert provider.calls == 1

    # Act
    cluster_result = service.cluster(0.7, threading.Event())

    # Assert
    assert cluster_result == 1
    assert next(person for person in service.people() if person.id == small.id).count == 3
    assert store.count(person_id=small.id) == 3


def test_confirmed_named_and_split_people_override_minimum(
    groups: tuple[Store, FaceService, Path],
) -> None:
    """Verify confirmed named and split people override minimum."""

    # Arrange
    store, service, _ = groups
    small, large = sorted(service.people(include_ignored=True), key=lambda person: person.count)
    small_faces = service.faces(person_id=small.id, include_ignored=True)
    service.confirm([small_faces[0].id])
    service.rename(large.id, "Alice")
    alice = service.faces(person_id=large.id)
    service.ignore([alice[0].id])

    # Act
    save_config(store, FaceConfig(minimum_faces=100))

    # Assert
    assert {person.id for person in service.people()} == {small.id, large.id}
    assert len(service.faces(person_id=large.id)) == 2
    assert service.faces(person_id=large.id, include_ignored=True)[0].ignored

    # Act
    separated = service.assign([small_faces[0].id], reject_current=True)

    # Assert
    assert service.faces(person_id=separated)[0].locked
    # Lowering the threshold never undoes a manual ignore or rejection.
    # Act
    save_config(store, FaceConfig(minimum_faces=1))

    # Assert
    assert service.faces(person_id=large.id, include_ignored=True)[0].ignored


def test_legacy_settings_default_and_widget_persistence(qtbot: QtBot, tmp_path: Path) -> None:
    """Verify legacy defaults and persist face detection and grouping settings from the dialog."""

    # Arrange
    store = Store(tmp_path / "db")
    with store.session.begin() as session:
        session.add(Setting(key="faces", value=json.dumps({"enabled": False})))

    # Act
    observed_load_config_1 = load_config(store)

    # Assert
    assert observed_load_config_1.minimum_faces == 3
    assert not observed_load_config_1.small_face_detection

    # Act
    config = replace(
        load_config(store),
        detector=str(tmp_path / "det.onnx"),
        recognizer=str(tmp_path / "rec.onnx"),
    )
    dialog = FaceSettings(config, manager=ModelManager(tmp_path / "models"))
    qtbot.addWidget(dialog)

    # Assert
    assert dialog.minimum_faces.value() == 3
    assert not dialog.small_face_detection.isChecked()

    # Arrange
    dialog.minimum_faces.setValue(5)
    dialog.small_face_detection.setChecked(True)
    dialog.accept()
    save_config(store, dialog.config)

    # Act
    observed_load_config_2 = load_config(store)

    # Assert
    assert observed_load_config_2.minimum_faces == store.minimum_faces() == 5
    assert observed_load_config_2.small_face_detection


def test_show_ignored_groups_allows_review_and_confirmation(
    qtbot: QtBot, groups: tuple[Store, FaceService, Path]
) -> None:
    """Verify show ignored groups allows review and confirmation."""

    # Arrange
    _, service, _ = groups
    view = PeopleView(service)
    qtbot.addWidget(view)
    view.show()
    qtbot.waitUntil(lambda: view.people.count() == 1)
    view.set_show_ignored_groups(True)
    qtbot.waitUntil(lambda: view.people.count() == 2)
    index = next(i for i, person in enumerate(view.people_records) if person.count == 2)

    # Act
    view.people.itemDoubleClicked.emit(view.people.item(index))
    qtbot.waitUntil(lambda: view.faces.count() == 2)

    # Assert
    assert "Below minimum" in view.faces.item(0).text()

    # Act / Assert
    view.faces.item(0).setSelected(True)
    view.confirm()
    qtbot.waitUntil(lambda: not view.mutations)
    view.set_show_ignored_groups(False)
    qtbot.waitUntil(lambda: view.people.count() == 2 and not view.jobs)
    view.close()


@pytest.mark.parametrize("minimum", [0, -1, 10001, 2.5, True])
def test_minimum_requires_positive_integer(minimum: int | float) -> None:
    """Verify minimum requires positive integer."""

    # Arrange
    # Act / Assert
    with pytest.raises(ValueError, match="Minimum faces"):
        # Cast preserves deliberately invalid runtime input for validation.
        FaceConfig(minimum_faces=cast(int, minimum)).validate()


def test_manual_ignores_do_not_count_and_are_never_automatically_restored(
    groups: tuple[Store, FaceService, Path],
) -> None:
    """Verify manual ignores do not count and are never automatically restored."""

    # Arrange
    store, service, _ = groups
    large = service.people()[0]
    face = service.faces(person_id=large.id)[0]

    # Act
    service.ignore([face.id])
    # The former group of three now has only two non-ignored automatic matches.
    # Assert
    assert not service.people()

    # Act
    save_config(store, FaceConfig(minimum_faces=2))

    # Assert
    assert len(service.people()) == 2
    assert len(service.faces(person_id=large.id)) == 2
    assert next(f for f in service.faces(include_ignored=True) if f.id == face.id).ignored
