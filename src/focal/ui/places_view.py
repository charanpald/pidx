"""Browse geotagged photos by city, town or village using a local picker."""

from __future__ import annotations

from collections import defaultdict

from PySide6.QtCore import QLocale, QModelIndex, QSignalBlocker, Qt, QThreadPool
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from focal.core.gazetteer import WORLD_BOUNDS
from focal.core.jobs import Job
from focal.core.search import SearchFilters
from focal.database.store import Store
from focal.services.places import PlaceGroup, PlacesService
from focal.ui.photo_grid import PhotoGrid, PhotoModel
from focal.ui.photo_viewer import PhotoViewer


class PlacesView(QWidget):
    """Show named localities and their full, paginated photo galleries."""

    def __init__(
        self,
        store: Store,
        pool: QThreadPool,
        viewer_pool: QThreadPool,
        parent: QWidget | None = None,
    ) -> None:
        """Build a searchable, keyboard-accessible picker and its associated photo gallery."""
        super().__init__(parent)
        self.store, self.pool, self.viewer_pool = store, pool, viewer_pool
        self.service = PlacesService(store)
        self.jobs: set[Job] = set()
        self.generation = 0
        self.selected_id: int | None = None

        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        heading = QLabel("Places")
        heading.setStyleSheet("font-size:24px; font-weight:600; padding:10px")
        header.addWidget(heading, 1)
        refresh = QPushButton("Refresh places")
        refresh.clicked.connect(self.reload)
        header.addWidget(refresh)
        layout.addLayout(header)

        content = QHBoxLayout()
        picker = QVBoxLayout()
        self.search = QLineEdit()
        self.search.setAccessibleName("Search places")
        self.search.setPlaceholderText("Search countries or places")
        self.search.setClearButtonEnabled(True)
        picker.addWidget(self.search)
        self.locations = QTreeWidget()
        self.locations.setHeaderHidden(True)
        self.locations.setAccessibleName("Photo places")
        self.locations.setMinimumWidth(250)
        picker.addWidget(self.locations)
        content.addLayout(picker, 1)

        gallery = QVBoxLayout()
        self.title = QLabel("All geotagged photos")
        gallery.addWidget(self.title)
        self.model = PhotoModel(store, pool)
        self.model.filters = SearchFilters(geo_bounds=WORLD_BOUNDS)
        self.model.failure.connect(self.error)
        self.grid = PhotoGrid(self.model)
        self.grid.setAccessibleName("Photos in selected place")
        self.grid.activated.connect(self.open_photo)
        gallery.addWidget(self.grid)
        content.addLayout(gallery, 3)
        layout.addLayout(content, 1)
        self.status = QLabel("Location data © GeoNames (CC BY 4.0)")
        layout.addWidget(self.status)

        self.search.textChanged.connect(self.filter_places)
        self.locations.currentItemChanged.connect(self.choose_place)

    def reload(self) -> None:
        """Update locality counts and gallery data asynchronously after catalog changes."""
        self.generation += 1
        generation = self.generation
        for pending in self.jobs:
            pending.cancel.set()
        self.model.refresh()
        job = Job(lambda cancel, progress: self.service.groups())

        def ready(groups: list[PlaceGroup]) -> None:
            """Apply a current result and retain the selected locality when it still exists."""
            if generation != self.generation:
                return
            self.show_groups(groups)
            self.status.setText(
                "Location data © GeoNames (CC BY 4.0)"
                if groups
                else "No geotagged photos. Rescan folders to update GPS metadata."
            )

        def failed(error: str) -> None:
            """Show errors only for the latest Places refresh."""
            if generation == self.generation:
                self.error(error)

        self.jobs.add(job)
        job.signals.result.connect(ready)
        job.signals.error.connect(failed)
        job.signals.finished.connect(lambda: self.jobs.discard(job))
        self.pool.start(job)

    def show_groups(self, groups: list[PlaceGroup]) -> None:
        """Build country branches and restore expansion and selection for existing places."""
        total = sum(group.count for group in groups)
        countries: dict[str, list[PlaceGroup]] = defaultdict(list)
        outlying = None
        for group in groups:
            if group.id == 0:
                outlying = group
            else:
                countries[group.country].append(group)
        expanded = {
            item.data(0, Qt.ItemDataRole.UserRole)
            for row in range(self.locations.topLevelItemCount())
            if (item := self.locations.topLevelItem(row)) is not None and item.isExpanded()
        }
        with QSignalBlocker(self.locations):
            self.locations.clear()
            all_photos = QTreeWidgetItem(self.locations, [f"All geotagged photos ({total:,})"])
            selected = all_photos
            for code in sorted(countries, key=lambda code: self.country_name(code).casefold()):
                places = countries[code]
                count = sum(place.count for place in places)
                country = QTreeWidgetItem(
                    self.locations, [f"{self.country_name(code)} ({count:,})"]
                )
                country.setData(0, Qt.ItemDataRole.UserRole, code)
                country.setExpanded(code in expanded)
                for place in places:
                    item = self.add_place(country, place)
                    if place.id == self.selected_id:
                        selected = item
                        country.setExpanded(True)
            if outlying is not None:
                item = self.add_place(self.locations, outlying)
                if self.selected_id == outlying.id:
                    selected = item
            self.locations.setCurrentItem(selected)
        self.filter_places(self.search.text())
        if selected == all_photos and self.selected_id is not None:
            self.choose_place(all_photos)

    @staticmethod
    def country_name(code: str) -> str:
        """Translate a GeoNames country code into the Qt territory display name."""
        territory = QLocale.codeToTerritory(code)
        if territory == QLocale.Country.AnyCountry:
            return code or "Unknown country"
        return QLocale.territoryToString(territory)

    @staticmethod
    def add_place(parent: QTreeWidget | QTreeWidgetItem, group: PlaceGroup) -> QTreeWidgetItem:
        """Append a gallery leaf with the locality's stable ID and visible photo count."""
        item = QTreeWidgetItem(parent, [f"{group.name} ({group.count:,})"])
        item.setData(0, Qt.ItemDataRole.UserRole, group)
        return item

    def filter_places(self, query: str) -> None:
        """Keep matching branches and expand them while searching for a country or locality."""
        query = query.strip().casefold()
        with QSignalBlocker(self.locations):
            for row in range(1, self.locations.topLevelItemCount()):
                item = self.locations.topLevelItem(row)
                if item is None:
                    continue
                group = item.data(0, Qt.ItemDataRole.UserRole)
                if isinstance(group, PlaceGroup):
                    item.setHidden(query not in group.name.casefold())
                    continue
                country_matches = isinstance(group, str) and (
                    query in self.country_name(group).casefold() or query == group.casefold()
                )
                visible = False
                for index in range(item.childCount()):
                    child = item.child(index)
                    if child is None:
                        continue
                    match = country_matches or query in child.text(0).casefold()
                    child.setHidden(not match)
                    visible |= match
                item.setHidden(not visible)
                if query and visible:
                    item.setExpanded(True)

    def choose_place(self, item: QTreeWidgetItem | None) -> None:
        """Refresh the gallery for a locality leaf or the all-photos row."""
        if item is None or item.childCount():
            return
        group = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(group, PlaceGroup):
            self.selected_id = group.id
            title = f"{group.name}, {self.country_name(group.country)}" if group.id else group.name
            self.title.setText(title)
            self.model.filters = SearchFilters(place_id=group.id)
        else:
            self.selected_id = None
            self.title.setText("All geotagged photos")
            self.model.filters = SearchFilters(geo_bounds=WORLD_BOUNDS)
        self.model.refresh()

    def error(self, error: str) -> None:
        """Report a failed Places query."""
        QMessageBox.warning(self, "Places", error.strip().splitlines()[-1])

    def open_photo(self, index: QModelIndex) -> None:
        """Open the selected photo and navigate the full filtered location in the viewer."""
        if index.isValid():
            viewer = PhotoViewer(
                [], index.row(), self.store, self.viewer_pool, self, browse=self.model.browse()
            )
            viewer.exec()
            viewer.deleteLater()
            self.model.refresh()

    def shutdown(self) -> None:
        """Discard pending locality results during application shutdown."""
        self.generation += 1
        for job in self.jobs:
            job.cancel.set()
