"""Exercise merge review and its persisted feedback with synthetic face crops."""

import threading
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from pytestqt.qtbot import QtBot
from sqlalchemy import select
from test_core import dataset
from test_faces import FakeProvider

from focal.ai.faces import FaceService, MergeSuggestion
from focal.ai.models import FaceConfig, save_config
from focal.core.scanner import scan
from focal.database.store import Face, FaceRejection, Photo, Store
from focal.ui.merge_review import MergeReviewDialog
from focal.ui.people_view import PeopleView


@pytest.fixture
def split_identity(tmp_path: Path) -> tuple[Store, FaceService, int, int]:
    """Seed two visually compatible groups supported by separate synthetic photos."""
    root = tmp_path / "photos"
    dataset(root)
    store = Store(tmp_path / "catalog")
    scan(store, root, tmp_path / "cache", threading.Event())
    service = FaceService(store)
    service.index(FakeProvider(), threading.Event())
    with store.session.begin() as session:
        faces = list(session.scalars(select(Face).order_by(Face.id)))
        for face in faces:
            Path(face.embedding_path).write_text("[1, 0]")
    named = service.assign([face.id for face in faces[:2]])
    service.rename(named, "Alex")
    other = service.assign([face.id for face in faces[2:]])
    with store.session.begin() as session:
        for face in session.scalars(select(Face).where(Face.person_id == other)):
            face.locked = False
    return store, service, named, other


@pytest.mark.parametrize("decision", ["Merge groups", "Keep separate", "Cancel"])
def test_review_possible_merges(
    qtbot: QtBot, split_identity: tuple[Store, FaceService, int, int], decision: str
) -> None:
    """Compare crops in People and persist only the selected review action."""
    # Arrange
    store, service, named, other = split_identity
    view = PeopleView(service, provider_factory=lambda _: FakeProvider())
    qtbot.addWidget(view)
    view.show()
    qtbot.waitUntil(lambda: view.merge_review_button.isEnabled() and not view.jobs)

    # Act
    view.merge_review_button.click()
    dialog = view.findChild(MergeReviewDialog)
    assert dialog is not None
    qtbot.waitUntil(dialog.merge_button.isEnabled)
    button = {
        "Merge groups": dialog.merge_button,
        "Keep separate": dialog.separate_button,
        "Cancel": dialog.cancel_button,
    }[decision]
    button.click()
    qtbot.waitUntil(lambda: not view.jobs)
    with store.session() as session:
        people = set(session.scalars(select(Face.person_id)))
        negative_matches = list(session.scalars(select(FaceRejection)))

    # Assert
    assert people == ({named} if decision == "Merge groups" else {named, other})
    assert len(negative_matches) == (4 if decision == "Keep separate" else 0)

    # Act
    service.cluster(0.65, threading.Event(), regroup=True)
    later = service.suggest_merge(named, 0.65, threading.Event())
    with store.session() as session:
        assignments_after_regroup = set(session.scalars(select(Face.person_id)))

    # Assert
    if decision == "Keep separate":
        assert assignments_after_regroup == {named, other}
        assert later is None

    # Cleanup
    view.close()


@pytest.mark.parametrize("finish_review", [False, True])
def test_merge_review_advances_in_the_same_dialog_after_merging_into_a_named_group(
    qtbot: QtBot, tmp_path: Path, finish_review: bool
) -> None:
    """Continue with the surviving group and preserve the first decision if cancelled."""
    # Arrange
    root = tmp_path / "photos"
    dataset(root, 6)
    store = Store(tmp_path / "catalog")
    save_config(store, FaceConfig(minimum_faces=1))
    scan(store, root, tmp_path / "cache", threading.Event())
    service = FaceService(store)
    service.index(FakeProvider(), threading.Event())
    with store.session() as session:
        faces = list(session.scalars(select(Face).order_by(Face.id)))
    for face in faces:
        Path(face.embedding_path).write_text("[1, 0]")
    named, selected, remaining = (
        service.assign([face.id for face in faces[index : index + 2]]) for index in (0, 2, 4)
    )
    service.rename(named, "Alex")
    view = PeopleView(service, provider_factory=lambda _: FakeProvider())
    qtbot.addWidget(view)
    view.show()
    qtbot.waitUntil(lambda: view.people.count() == 3 and not view.jobs)
    row = next(
        row
        for row in range(view.people.count())
        if view.people.item(row).data(Qt.ItemDataRole.UserRole) == selected
    )
    view.people.setCurrentRow(row)

    # Act
    view.merge_review_button.click()
    dialog = view.findChild(MergeReviewDialog)
    assert dialog is not None
    qtbot.waitUntil(dialog.merge_button.isEnabled)

    # Assert
    assert [label.text() for label in dialog.names] == [f"Person {selected}", "Alex"]

    # Act
    dialog.merge_button.click()
    qtbot.waitUntil(dialog.separate_button.isEnabled)

    # Assert
    assert view.findChild(MergeReviewDialog) is dialog and dialog.isVisible()
    assert [label.text() for label in dialog.names] == [f"Person {remaining}", "Alex"]
    assert dialog.cancel_button.text() == "Cancel" and dialog.cancel_button.isEnabled()

    # Act
    button = dialog.separate_button if finish_review else dialog.cancel_button
    button.click()
    qtbot.waitUntil(lambda: not view.jobs)
    groups = {person.id: person.count for person in service.people()}
    next_suggestion = service.suggest_merge(named, 0.65, threading.Event())

    # Assert
    assert groups == {named: 4, remaining: 2}
    if finish_review:
        assert view.findChild(MergeReviewDialog) is dialog and dialog.isVisible()
        assert dialog.note.text() == "No more possible merges."
        assert dialog.cancel_button.text() == "Close"
        assert next_suggestion is None
    else:
        assert view.merge_review_dialog is None
        assert next_suggestion is not None and next_suggestion.source.person_id == remaining

    # Cleanup
    view.cancel()
    view.close()


def test_cancel_merge_review_stops_an_active_lookup(
    qtbot: QtBot,
    split_identity: tuple[Store, FaceService, int, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel from the loading state and prevent a late result from reopening the dialog."""
    # Arrange
    _, service, _, _ = split_identity
    started, cancelled = threading.Event(), threading.Event()

    def search(
        person_id: int,
        threshold: float,
        cancel: threading.Event,
        *,
        excluded_person_ids: frozenset[int],
    ) -> MergeSuggestion | None:
        """Simulate a slow scan until the dialog sets its cancellation token."""
        started.set()
        if cancel.wait(timeout=4):
            cancelled.set()
        return None

    monkeypatch.setattr(service, "suggest_merge", search)
    view = PeopleView(service, provider_factory=lambda _: FakeProvider())
    qtbot.addWidget(view)
    view.show()
    qtbot.waitUntil(lambda: view.merge_review_button.isEnabled() and not view.jobs)

    # Act
    view.merge_review_button.click()
    qtbot.waitUntil(started.is_set)
    dialog = view.findChild(MergeReviewDialog)
    assert dialog is not None
    dialog.cancel_button.click()
    qtbot.waitUntil(lambda: not view.jobs)

    # Assert
    assert cancelled.is_set()
    assert view.merge_review_dialog is None
    assert view.merge_review_button.isEnabled()

    # Cleanup
    view.close()


@pytest.mark.parametrize(
    "conflict", ["shared photo", "different model", "single match", "rejection"]
)
def test_merge_review_requires_compatible_independent_evidence(
    split_identity: tuple[Store, FaceService, int, int], conflict: str
) -> None:
    """Exclude incompatible groups even when another pair of faces looks identical."""
    # Arrange
    store, service, named, other = split_identity
    with store.session.begin() as session:
        left = session.scalars(select(Face).where(Face.person_id == named)).first()
        right = list(session.scalars(select(Face).where(Face.person_id == other)))
        assert left is not None
        if conflict == "shared photo":
            right[0].photo_id = left.photo_id
            right[0].source_checksum = left.source_checksum
            right[0].ordinal = 1
        elif conflict == "single match":
            Path(right[0].embedding_path).write_text("[0, 1]")
        elif conflict == "rejection":
            session.add(FaceRejection(face_id=left.id, person_id=other))
        else:
            for face in right:
                face.model_id = "synthetic-incompatible"

    # Act
    suggestion = service.suggest_merge(named, 0.65, threading.Event())

    # Assert
    assert suggestion is None


def test_merge_review_validates_that_the_groups_are_still_current(
    split_identity: tuple[Store, FaceService, int, int],
) -> None:
    """Refuse a stale suggestion when an overlapping photo was added before confirmation."""
    # Arrange
    store, service, named, _ = split_identity
    suggestion = service.suggest_merge(named, 0.65, threading.Event())
    assert suggestion is not None
    with store.session.begin() as session:
        left = session.get_one(Face, suggestion.target.face_id)
        right = session.get_one(Face, suggestion.source.face_id)
        right.photo_id = left.photo_id
        right.source_checksum = left.source_checksum
        right.ordinal = 1

    # Act / Assert
    with pytest.raises(ValueError, match="groups changed"):
        service.decide_merge(suggestion, merge=True)


@pytest.mark.parametrize("select_named_group", [False, True])
def test_merge_review_finds_matches_at_the_end_of_a_groups_timeline(
    tmp_path: Path, select_named_group: bool
) -> None:
    """Find a split supported by recent photos even when older examples look different."""
    # Arrange
    root = tmp_path / "photos"
    dataset(root, 12)
    store = Store(tmp_path / "catalog")
    save_config(store, FaceConfig(minimum_faces=1))
    scan(store, root, tmp_path / "cache", threading.Event())
    service = FaceService(store)
    service.index(FakeProvider(), threading.Event())
    with store.session.begin() as session:
        rows = list(session.execute(select(Face, Photo).join(Photo).order_by(Face.id)))
        for index, (face, photo) in enumerate(rows):
            photo.capture = f"2024:01:{index + 1:02} 10:00:00"
            vector = "[0, 1]" if index < 8 else "[1, 0]" if index < 10 else "[0.8, 0.6]"
            Path(face.embedding_path).write_text(vector)
        established_ids = [face.id for face, _ in rows[:10]]
        recent_ids = established_ids[-2:]
        split_ids = [face.id for face, _ in rows[10:]]
    named = service.assign(established_ids)
    service.rename(named, "Alex")
    split = service.assign(split_ids)

    # Act
    suggestion = service.suggest_merge(
        named if select_named_group else split, 0.7, threading.Event()
    )
    current_groups = {person.id for person in service.people()}

    # Assert
    assert suggestion is not None
    assert suggestion.target.person_id == named
    assert suggestion.target.face_id in recent_ids
    assert suggestion.source.person_id == split
    assert suggestion.source.face_id in split_ids
    assert current_groups == {named, split}
