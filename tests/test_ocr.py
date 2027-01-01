"""Exercise searchable document and screenshot text with generated images and local test engines."""

from __future__ import annotations

import os
import shutil
import sys
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image
from PySide6.QtCore import Qt
from pytestqt.qtbot import QtBot

from focal.ai import ocr
from focal.ai.ocr import TesseractOCR
from focal.core.scanner import scan
from focal.core.search import SearchFilters
from focal.database.store import Photo, PhotoCaption, Store
from focal.services.ocr import OCRBatchResult, OCRService
from focal.services.tags import TagService
from focal.ui.main_window import MainWindow


@pytest.fixture
def ocr_library(tmp_path: Path) -> tuple[Store, dict[str, int]]:
    """Upgrade a caption-era catalog containing manual Documents, screenshots, and ordinary photos."""
    root = tmp_path / "photos"
    (root / "Screenshots").mkdir(parents=True)
    for name in (
        "receipt.png",
        "Screen Shot 2026.png",
        "Screenshots/shared.png",
        "ordinary.png",
        "Screenshot video.png",
    ):
        with Image.new("RGBA", (200, 140), (0, 0, 0, 0)) as image:
            image.save(root / name)
    catalog = tmp_path / "catalog.sqlite"
    previous = Store(catalog)
    scan(previous, root, tmp_path / "cache", threading.Event())
    photos = {photo.filename: photo.id for photo in previous.page()}
    TagService(previous).set_manual_tag([photos["receipt.png"]], "document", accepted=True)
    with previous.session.begin() as session:
        session.get_one(Photo, photos["Screenshot video.png"]).is_video = True
        session.add(
            PhotoCaption(
                photo_id=photos["receipt.png"],
                text="Receipt caption",
                search_text="receipt caption",
            )
        )
    with previous.engine.begin() as connection:
        connection.exec_driver_sql("DROP TABLE photo_ocr")
        connection.exec_driver_sql("UPDATE alembic_version SET version_num='0013_photo_captions'")
    previous.engine.dispose()
    return Store(catalog), photos


def test_ocr_batch_resumes_and_searches_only_current_results(
    ocr_library: tuple[Store, dict[str, int]],
) -> None:
    """Reuse finished and empty results, exclude videos, and invalidate stale searchable text."""
    # Arrange
    store, photos = ocr_library
    calls: list[str] = []
    stop = True

    class SyntheticOCR:
        """Return literal synthetic OCR and simulate cancellation at the second image."""

        model_fingerprint = "synthetic-ocr"

        def recognize(self, path: Path, cancel: threading.Event) -> str:
            """Emit fixed text or an empty result for the unnamed screenshot."""
            calls.append(path.name)
            if stop and len(calls) == 2:
                cancel.set()
                raise CancelledError
            return "" if path.name == "shared.png" else "Straße\n100%  INV-402"

    service = OCRService(store, lambda _: SyntheticOCR())

    # Act
    first = service.index_documents(threading.Event(), lambda _: None)
    stop = False
    resumed = service.index_documents(threading.Event(), lambda _: None)
    offline = service.index_documents(threading.Event(), lambda _: None)
    matches = store.page(filters=SearchFilters(ocr_text="STRASSE  100%"))
    documents = store.page(filters=SearchFilters(ocr_text="INV-402", documents_only=True))
    false_matches = store.page(filters=SearchFilters(ocr_text="100_"))
    manual = store.page(filters=SearchFilters(caption="receipt caption"))

    # Assert
    assert first == OCRBatchResult(indexed=1, cancelled=True)
    assert resumed == OCRBatchResult(indexed=2, reused=1)
    assert offline == OCRBatchResult(reused=3)
    assert set(calls) == {"receipt.png", "Screen Shot 2026.png", "shared.png"}
    assert len(calls) == 4 and service.saved_text(photos["shared.png"]) == ""
    assert {photo.id for photo in matches} == {
        photos["receipt.png"],
        photos["Screen Shot 2026.png"],
    }
    assert [photo.id for photo in documents] == [photos["receipt.png"]]
    assert not false_matches and [photo.id for photo in manual] == [photos["receipt.png"]]

    # Act
    with store.session.begin() as session:
        session.get_one(Photo, photos["receipt.png"]).checksum = "changed source"
        session.get_one(Photo, photos["Screen Shot 2026.png"]).trashed = True
    stale_matches = store.page(filters=SearchFilters(ocr_text="INV-402"))
    recognized = service.recognize_photo(photos["ordinary.png"], threading.Event())
    explicit = store.page(filters=SearchFilters(ocr_text="INV-402"))

    # Assert
    assert not stale_matches
    assert recognized == "Straße\n100%  INV-402"
    assert [photo.id for photo in explicit] == [photos["ordinary.png"]]


@pytest.fixture
def local_ocr_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Create a Tesseract-shaped local executable and generated English model marker."""
    data = tmp_path / "tessdata"
    data.mkdir()
    (data / "eng.traineddata").write_bytes(b"synthetic English model")
    executable = tmp_path / "tesseract"
    executable.write_text(
        f"#!{sys.executable}\n"
        "from pathlib import Path\n"
        "from PIL import Image\n"
        "import os, sys, time\n"
        "args = sys.argv[1:]\n"
        "if args == ['--list-langs']:\n"
        "    print(f'List of available languages in \"{Path(__file__).parent / 'tessdata'}\" (1):\\neng')\n"
        "    raise SystemExit(0)\n"
        "assert args[:2] == ['stdin', 'stdout']\n"
        "assert args[4:] == ['-l', 'eng', '--psm', '3']\n"
        "with Image.open(sys.stdin.buffer) as image:\n"
        "    assert image.mode == 'RGB' and image.getpixel((0, 0)) == (255, 255, 255)\n"
        "if marker := os.getenv('PIDX_TEST_OCR_MARKER'):\n"
        "    Path(marker).touch()\n"
        "    time.sleep(30)\n"
        "print('Invoice\\nINV-402')\n"
    )
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", os.pathsep.join((str(tmp_path), os.environ.get("PATH", ""))))


def test_documents_ocr_window_and_search(
    qtbot: QtBot, tmp_path: Path, ocr_library: tuple[Store, dict[str, int]], local_ocr_command: None
) -> None:
    """Index through the Documents action, search literal OCR text, and display it per photo."""
    # Arrange
    store, photos = ocr_library
    window = MainWindow(store, tmp_path / "cache")
    qtbot.addWidget(window)

    # Act
    window.show()
    window.sidebar.setCurrentItem(
        window.sidebar.findItems("Documents", Qt.MatchFlag.MatchExactly)[0]
    )
    window.ocr_button.click()
    dialog = window.ocr_dialog
    assert dialog is not None
    dialog.start_button.click()
    qtbot.waitUntil(lambda: dialog.job is None)

    # Assert
    assert dialog.status.text() == "3 indexed, 0 already current, 0 failed."

    # Act
    dialog.search_button.click()
    qtbot.waitUntil(lambda: window.showing_search and window.search_view.loaded_config)
    window.search_view.ocr_text.setText("invoice inv-402")
    qtbot.keyClick(window.search_view.ocr_text, Qt.Key.Key_Return)
    qtbot.waitUntil(
        lambda: window.search_view.search_job is None and bool(window.search_view.model.ranked_ids)
    )
    window.open_ocr(photos["receipt.png"])
    photo_dialog = window.ocr_dialog
    assert photo_dialog is not None
    qtbot.waitUntil(lambda: photo_dialog.job is None)

    # Assert
    assert window.search_view.filters_group.isVisible()
    assert set(window.search_view.model.ranked_ids or ()) == {
        photos["receipt.png"],
        photos["Screen Shot 2026.png"],
        photos["shared.png"],
    }
    assert photo_dialog.text.toPlainText() == "Invoice\nINV-402"

    # Cleanup
    photo_dialog.reject()
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible())


def test_model_fingerprint_tracks_english_data(tmp_path: Path, local_ocr_command: None) -> None:
    """Treat a change to the installed language data as a new OCR model version."""
    # Arrange
    original = TesseractOCR(threading.Event())
    data = tmp_path / "tessdata" / "eng.traineddata"

    # Act
    data.write_bytes(b"updated synthetic English model")
    updated = TesseractOCR(threading.Event())

    # Assert
    assert original.model_fingerprint != updated.model_fingerprint


def test_flatpak_recognizes_text_through_host_tesseract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_ocr_command: None
) -> None:
    """Use the host bridge when the sandbox has no local Tesseract and share image bytes only."""
    # Arrange
    native = TesseractOCR(threading.Event())
    host_root = tmp_path / "host"
    executable = tmp_path / "tesseract"
    mounted = host_root / tmp_path.relative_to("/")
    mounted.mkdir(parents=True)
    shutil.copy(executable, mounted / executable.name)
    shutil.copytree(tmp_path / "tessdata", mounted / "tessdata")
    info = tmp_path / ".flatpak-info"
    info.touch()
    spawn = tmp_path / "flatpak-spawn"
    spawn.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "assert sys.argv[1:5] == ['--host', '--watch-bus', '--clear-env', '--directory=/']\n"
        "os.execv(sys.argv[5], sys.argv[5:])\n"
    )
    spawn.chmod(0o700)
    monkeypatch.setattr(ocr, "FLATPAK_INFO", info)
    monkeypatch.setattr(ocr, "HOST_ROOT", host_root)
    monkeypatch.setattr(ocr, "HOST_TESSERACT", executable)
    monkeypatch.setattr(
        ocr.shutil, "which", lambda name: str(spawn) if name == "flatpak-spawn" else None
    )
    image_path = tmp_path / "page.png"
    with Image.new("RGB", (100, 100), "white") as image:
        image.save(image_path)

    # Act
    hosted = TesseractOCR(threading.Event())
    text = hosted.recognize(image_path, threading.Event())

    # Assert
    assert hosted.engine.host_root == host_root
    assert hosted.model_fingerprint == native.model_fingerprint
    assert text == "Invoice\nINV-402"


def test_cancelling_ocr_stops_the_running_process(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_ocr_command: None
) -> None:
    """Cancel recognition after the local process starts and before it writes any result."""
    # Arrange
    image_path = tmp_path / "page.png"
    marker = tmp_path / "ocr-process-started"
    with Image.new("RGB", (100, 100), "white") as image:
        image.save(image_path)
    monkeypatch.setenv("PIDX_TEST_OCR_MARKER", str(marker))
    token = threading.Event()
    provider = TesseractOCR(token)

    # Act / Assert
    with ThreadPoolExecutor(max_workers=1) as workers:
        work = workers.submit(provider.recognize, image_path, token)
        try:
            qtbot.waitUntil(marker.is_file)
        finally:
            token.set()
        with pytest.raises(CancelledError):
            work.result(timeout=5)
