"""Verify batch identity decisions with generated crops and local catalog state."""

import threading
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel
from pytestqt.qtbot import QtBot
from sqlalchemy import select
from test_core import dataset
from test_faces import FakeProvider

from focal.ai.faces import FaceService
from focal.ai.models import FaceConfig, save_config
from focal.core.scanner import scan
from focal.database.store import Face, FaceRejection, Store
from focal.ui import people_view
from focal.ui.batch_people_review import BatchPeopleReviewDialog
from focal.ui.people_view import PeopleView


@pytest.fixture
def candidates(tmp_path: Path) -> tuple[Store, FaceService, list[int]]:
    """Seed five groups with compatible synthetic embeddings and separate source photos."""
    root = tmp_path / "photos"
    dataset(root, 10)
    store = Store(tmp_path / "catalog")
    save_config(store, FaceConfig(minimum_faces=1))
    scan(store, root, tmp_path / "cache", threading.Event())
    service = FaceService(store)
    service.index(FakeProvider(), threading.Event())
    with store.session() as session:
        faces = list(session.scalars(select(Face).order_by(Face.id)))
    for face in faces:
        Path(face.embedding_path).write_text("[1, 0]")
    people = [service.assign([face.id for face in faces[i : i + 2]]) for i in range(0, 10, 2)]
    service.rename(people[0], "Alex")
    return store, service, people


@pytest.mark.parametrize("apply", [False, True])
def test_batch_people_review_stages_multiple_group_decisions(
    qtbot: QtBot, candidates: tuple[Store, FaceService, list[int]], apply: bool
) -> None:
    """Stage dated comparisons together and save only explicitly applied choices."""
    # Arrange
    store, service, people = candidates
    named, anchor, extra, separate, later = people
    view = PeopleView(service, provider_factory=lambda _: FakeProvider())
    qtbot.addWidget(view)
    view.show()
    qtbot.waitUntil(lambda: view.people.count() == 5 and not view.jobs)
    row = next(
        row
        for row in range(view.people.count())
        if view.people.item(row).data(Qt.ItemDataRole.UserRole) == anchor
    )
    view.people.setCurrentRow(row)

    # Act
    view.batch_review_button.click()
    dialog = view.findChild(BatchPeopleReviewDialog)
    assert dialog is not None
    qtbot.waitUntil(lambda: len(dialog.choices) == 4 and not view.jobs)
    labels = [label.text() for label in dialog.findChildren(QLabel)]
    choices = {pair.other(anchor).person_id: choice for pair, choice in dialog.choices}
    choices[named].setCurrentIndex(1)
    choices[extra].setCurrentIndex(1)
    choices[separate].setCurrentIndex(2)

    # Assert
    assert any("2024-04-12" in label for label in labels)
    assert dialog.note.text() == "Merging keeps the group for Alex."
    assert dialog.apply_button.isEnabled() and choices[later].currentIndex() == 0
    assert {person.id for person in service.people()} == set(people)

    # Act
    button = dialog.apply_button if apply else dialog.cancel_button
    button.click()
    qtbot.waitUntil(lambda: not view.jobs)
    counts = {person.id: person.count for person in service.people()}
    with store.session() as session:
        negatives = list(session.scalars(select(FaceRejection)))
    remaining = service.suggest_merges(named, 0.65, threading.Event())

    # Assert
    if apply:
        assert counts == {named: 6, separate: 2, later: 2}
        assert len(negatives) == 8
        assert [pair.other(named).person_id for pair in remaining] == [later]
        assert view.findChild(BatchPeopleReviewDialog) is dialog and dialog.isVisible()
    else:
        assert counts == dict.fromkeys(people, 2)
        assert not negatives and view.merge_review_dialog is None

    # Cleanup
    view.cancel()
    view.close()


def test_batch_merge_rolls_back_when_two_chosen_candidates_conflict(
    candidates: tuple[Store, FaceService, list[int]],
) -> None:
    """Refuse a transitive same-photo collision without committing an earlier merge."""
    # Arrange
    store, service, people = candidates
    anchor, left_id, right_id = people[:3]
    with store.session.begin() as session:
        left = session.scalars(select(Face).where(Face.person_id == left_id)).first()
        right = session.scalars(select(Face).where(Face.person_id == right_id)).first()
        assert left is not None and right is not None
        right.photo_id = left.photo_id
        right.source_checksum = left.source_checksum
        right.ordinal = 1
    pairs = service.suggest_merges(anchor, 0.65, threading.Event())
    selected = [
        (pair, True) for pair in pairs if pair.other(anchor).person_id in (left_id, right_id)
    ]
    assert len(selected) == 2

    # Act / Assert
    with pytest.raises(ValueError, match="share a photo"):
        service.decide_merge_batch(anchor, selected)
    assert {person.id: person.count for person in service.people()} == dict.fromkeys(people, 2)


def test_skipping_a_batch_shows_later_candidates_without_editing_groups(
    qtbot: QtBot, candidates: tuple[Store, FaceService, list[int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Continue beyond the first page without writing decisions for skipped groups."""
    # Arrange
    _, service, people = candidates
    monkeypatch.setattr(people_view, "BATCH_SIZE", 2)
    view = PeopleView(service, provider_factory=lambda _: FakeProvider())
    qtbot.addWidget(view)
    view.show()
    qtbot.waitUntil(lambda: view.people.count() == 5 and not view.jobs)
    anchor = view.selected
    assert anchor is not None

    # Act
    view.batch_review_button.click()
    dialog = view.findChild(BatchPeopleReviewDialog)
    assert dialog is not None
    qtbot.waitUntil(dialog.skip_button.isEnabled)
    first = {pair.other(anchor.id).person_id for pair, _ in dialog.choices}
    dialog.skip_button.click()
    qtbot.waitUntil(lambda: not view.jobs)
    second = {pair.other(anchor.id).person_id for pair, _ in dialog.choices}
    counts = {person.id: person.count for person in service.people()}

    # Assert
    assert len(first) == len(second) == 2
    assert first.isdisjoint(second)
    assert first | second == set(people) - {anchor.id}
    assert counts == dict.fromkeys(people, 2)

    # Cleanup
    view.cancel()
    view.close()
