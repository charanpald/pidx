"""Browse geotagged photos with bundled offline geometry and keyboard controls."""

from __future__ import annotations

import json
from importlib.resources import files

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QGraphicsItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from focal.core.jobs import Job
from focal.core.search import SearchFilters
from focal.database.store import Store
from focal.services.places import LocationCluster, PlacesService, project, unproject
from focal.ui.photo_grid import PhotoGrid, PhotoModel
from focal.ui.photo_viewer import PhotoViewer


class MapCanvas(QGraphicsView):
    """Render offline geometry with pointer and keyboard navigation."""

    viewportChanged = Signal()
    clusterClicked = Signal(object)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Initialize an offline world viewport with keyboard and pointer navigation."""
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setSceneRect(-180, -90, 360, 180)
        self.setBackgroundBrush(QColor("#dbe9f0"))
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMinimumHeight(250)
        self.fitted = False
        self.user_zoomed = False
        self.press_position = QPointF()
        self.setAccessibleName("Offline photo map")
        self.setAccessibleDescription(
            "Arrow keys pan; plus and minus zoom; Home fits the world. Use Location groups to browse geotagged photos with the keyboard."
        )

    def fit_world(self) -> None:
        """Fit all bundled world geometry into the current map viewport."""
        self.user_zoomed = False
        self.fitInView(QRectF(-180, -90, 360, 180), Qt.AspectRatioMode.KeepAspectRatio)
        self.fitted = True
        self.viewportChanged.emit()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Refit the displayed content when the widget changes size."""
        super().resizeEvent(event)
        if not self.user_zoomed:
            self.fit_world()
        else:
            self.viewportChanged.emit()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """Handle keyboard navigation and request updated viewport results."""
        if event.key() == Qt.Key.Key_Home:
            self.fit_world()
            return
        if event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Minus):
            factor = 0.8 if event.key() == Qt.Key.Key_Minus else 1.25
            if 0.5 <= self.transform().m11() * factor <= 10000:
                self.user_zoomed = True
                self.scale(factor, factor)
        else:
            super().keyPressEvent(event)
        self.viewportChanged.emit()

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Apply bounded pointer-centered zoom for mouse-wheel input."""
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        scale = self.transform().m11() * factor
        if 0.5 <= scale <= 10000:
            self.user_zoomed = True
            self.scale(factor, factor)
            self.viewportChanged.emit()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Record the press location before beginning map interaction."""
        self.press_position = event.position()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """Select a clicked location cluster or finish panning the map."""
        if (event.position() - self.press_position).manhattanLength() < 5:
            item = self.itemAt(event.position().toPoint())
            while item is not None and item.data(0) is None:
                item = item.parentItem()
            if item is not None and isinstance(item.data(0), LocationCluster):
                self.clusterClicked.emit(item.data(0))
        super().mouseReleaseEvent(event)
        self.viewportChanged.emit()

    def bounds(self) -> tuple[float, float, float, float]:
        """Return the viewport as clamped south, west, north, and east coordinates."""
        rectangle = self.mapToScene(self.viewport().rect()).boundingRect()
        north, west = unproject(rectangle.left(), rectangle.top())
        south, east = unproject(rectangle.right(), rectangle.bottom())
        return south, west, north, east


class PlacesView(QWidget):
    """Show offline location clusters and their filtered photo grids."""

    def __init__(
        self,
        store: Store,
        pool: QThreadPool,
        viewer_pool: QThreadPool,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """Load bundled map geometry and connect location groups to virtual photo browsing."""
        super().__init__(parent)
        self.canvas: MapCanvas
        self.store, self.pool, self.viewer_pool = store, pool, viewer_pool
        self.service = PlacesService(store)
        self.jobs: set[Job] = set()
        self.markers: list = []
        self.generation = 0
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        heading = QLabel("Places · Offline map")
        heading.setStyleSheet("font-size:24px; font-weight:600; padding:10px")
        header.addWidget(heading, 1)
        self.locations = QComboBox()
        self.locations.setAccessibleName("Location groups")
        self.locations.setPlaceholderText("Choose a location group…")
        self.locations.setMaximumWidth(330)
        self.locations.currentIndexChanged.connect(self.choose_location)
        header.addWidget(self.locations)
        fit = QPushButton("Fit world")
        fit.clicked.connect(lambda: self.canvas.fit_world())
        header.addWidget(fit)
        refresh = QPushButton("Refresh locations")
        refresh.clicked.connect(self.reload)
        header.addWidget(refresh)
        layout.addLayout(header)
        self.status = QLabel(
            "Made with Natural Earth · No network requests. Zoom/pan and select a cluster to browse."
        )
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.canvas = MapCanvas(self)
        layout.addWidget(self.canvas, 2)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(150)
        self.timer.timeout.connect(self.reload)
        self.canvas.viewportChanged.connect(lambda: self.timer.start())
        self.canvas.clusterClicked.connect(self.select_cluster)
        self.model = PhotoModel(store, pool)
        self.model.ranked_ids = ()
        self.model.failure.connect(self.error)
        self.grid = PhotoGrid(self.model)
        self.grid.setAccessibleName("Photos in selected location")
        self.grid.activated.connect(self.open_photo)
        layout.addWidget(self.grid, 1)
        job = Job(
            lambda cancel, progress: json.loads(
                files("focal").joinpath("resources/world_land.json").read_text()
            )
        )

        def ready(polygons: list[list[list[float]]]) -> None:
            """Apply a completed worker result only to the current view generation."""
            path = QPainterPath()
            for polygon in polygons:
                if not polygon:
                    continue
                path.moveTo(*project(polygon[0][1], polygon[0][0]))
                for longitude, latitude in polygon[1:]:
                    path.lineTo(*project(latitude, longitude))
                path.closeSubpath()
            pen = QPen(QColor("#9aaea7"))
            pen.setCosmetic(True)
            land = self.canvas.scene().addPath(path, pen, QBrush(QColor("#f2f0df")))
            land.setZValue(-2)
            grid_pen = QPen(QColor("#bbcdd5"))
            grid_pen.setCosmetic(True)
            for longitude in range(-180, 181, 60):
                item = self.canvas.scene().addLine(longitude, -90, longitude, 90, grid_pen)
                item.setZValue(-1)
            for latitude in range(-60, 61, 30):
                item = self.canvas.scene().addLine(-180, latitude, 180, latitude, grid_pen)
                item.setZValue(-1)
            self.canvas.fit_world()

        job.signals.result.connect(ready)
        self.track(job)
        self.model.refresh()

    def track(self, job: Job) -> None:
        """Retain worker references and connect completion, failure, and UI-state handlers."""
        self.jobs.add(job)
        job.signals.error.connect(self.error)
        job.signals.finished.connect(lambda: self.jobs.discard(job))
        self.pool.start(job)

    def error(self, error: str) -> None:
        """Report an operation failure without modifying original photos."""
        QMessageBox.warning(self, "Places", error.strip().splitlines()[-1])

    def reload(self) -> None:
        """Load current records asynchronously and ignore obsolete view results."""
        self.generation += 1
        generation = self.generation
        bounds = self.canvas.bounds()
        step = max(0.01, min(45, 40 / max(0.1, self.canvas.transform().m11())))
        job = Job(lambda cancel, progress: self.service.clusters(bounds, step))

        def ready(clusters: list[LocationCluster]) -> None:
            """Apply a completed worker result only to the current view generation."""
            if generation != self.generation:
                return
            for marker in self.markers:
                self.canvas.scene().removeItem(marker)
            self.markers.clear()
            with QSignalBlocker(self.locations):
                self.locations.clear()
                for cluster in clusters:
                    self.locations.addItem(
                        f"{cluster.count} photos near {cluster.latitude:.3f}, {cluster.longitude:.3f}",
                        cluster,
                    )
                self.locations.setCurrentIndex(-1)
            for cluster in clusters:
                x, y = project(cluster.latitude, cluster.longitude)
                circle = self.canvas.scene().addEllipse(
                    -10, -10, 20, 20, QPen(QColor("#ffffff")), QBrush(QColor("#6863d9"))
                )
                circle.setPos(x, y)
                circle.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                circle.setData(0, cluster)
                circle.setZValue(2)
                circle.setToolTip(
                    f"{cluster.count} photos · {cluster.latitude:.4f}, {cluster.longitude:.4f}"
                )
                if cluster.count > 1:
                    label = self.canvas.scene().addSimpleText(str(cluster.count))
                    label.setParentItem(circle)
                    label.setBrush(QColor("white"))
                    label.setPos(
                        -label.boundingRect().width() / 2, -label.boundingRect().height() / 2
                    )
                self.markers.append(circle)
            self.status.setText(
                f"{sum(cluster.count for cluster in clusters):,} geotagged photos in this view. "
                "Made with Natural Earth · Offline. Select a cluster; rescan folders to update GPS metadata."
            )

        job.signals.result.connect(ready)
        self.track(job)

    def choose_location(self, row: int) -> None:
        """Browse the selected accessible location group without requiring a pointer."""
        cluster = self.locations.itemData(row)
        if isinstance(cluster, LocationCluster):
            self.select_cluster(cluster)

    def select_cluster(self, cluster: LocationCluster) -> None:
        """Apply the clicked cluster bounds to the virtual photo grid."""
        self.model.filters = SearchFilters(geo_bounds=cluster.bounds)
        self.model.ranked_ids = None
        self.model.refresh()

    def open_photo(self, index: QtCore.QModelIndex) -> None:
        """Open the selected row with navigation across the full filtered catalog."""
        if index.isValid():
            viewer = PhotoViewer(
                [], index.row(), self.store, self.viewer_pool, self, browse=self.model.browse()
            )
            viewer.exec()
            viewer.deleteLater()
            self.model.refresh()

    def shutdown(self) -> None:
        """Stop new work and preserve unfinished local indexing for restart."""
        self.timer.stop()
        self.generation += 1
        for job in self.jobs:
            job.cancel.set()
