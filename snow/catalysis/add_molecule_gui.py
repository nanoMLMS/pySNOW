"""Qt/PyVista interface for placing one molecule on an XYZ/extxyz structure.

Install the ``gui`` extra, then run with
``python -m snow.catalysis.add_molecule_gui``.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from snow.catalysis.add_molecule import (
    add_molecule,
    fourplet_normal,
    locally_normal_direction,
    triplet_normal,
)
from snow.descriptors.coordination import coordination_number
from snow.descriptors.surface_lae import surface_lae
from snow.io import read_xyz
from snow.misc.sagcn import (
    bridge_gcn,
    four_hollow_gcn,
    nanoalloy_agcn_calculator,
    three_hollow_gcn,
)

_PROPERTIES = "species:S:1:pos:R:3"
_SITE_TYPES = {
    "atop": 0,
    "bridge": 1,
    "three-hollow": 2,
    "four-hollow": 3,
}
_LAE_CLASSIFICATION_CODES = {
    "shell": 0,
    "isolated": 1,
    "pure": 2,
    "mixed": 3,
    "NA": -1,
}
_SELECTION_MODES = ("Adsorption site type", "Neighbour composition")


@dataclass(frozen=True)
class AdsorptionSite:
    type_name: str
    position: np.ndarray
    atom_indices: tuple[int, ...]
    sgcn: float
    chemical_environment: str = "NA"


def _composition_label(values) -> str:
    counts = Counter(values)
    return "".join(
        f"{value}{count}" for value, count in sorted(counts.items())
    )


def _atom_composition(
    atom_indices, values, fallback: str = "NA"
) -> str:
    labels = []
    for index in atom_indices:
        index = int(index)
        labels.append(str(values[index]) if index < len(values) else fallback)
    return _composition_label(labels)


def _sort_site_indices(
    indices: list[int],
    sites: list[AdsorptionSite],
    field: str,
    descending: bool = False,
) -> list[int]:
    if field == "type":
        return sorted(
            indices,
            key=lambda index: sites[index].type_name.casefold(),
            reverse=descending,
        )
    if field == "sgcn":
        return sorted(
            indices,
            key=lambda index: sites[index].sgcn,
            reverse=descending,
        )
    if field == "position":
        return sorted(
            indices,
            key=lambda index: tuple(float(value) for value in sites[index].position),
            reverse=descending,
        )
    if field == "atoms":
        return sorted(
            indices,
            key=lambda index: sites[index].atom_indices,
            reverse=descending,
        )
    raise ValueError(f"Unknown adsorption-site sort field: {field}")


def _vector(values: tuple[str, str, str], label: str) -> np.ndarray:
    try:
        vector = np.asarray([float(value) for value in values], dtype=float)
    except ValueError as exc:
        raise ValueError(f"{label} must contain three numbers") from exc
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{label} values must be finite")
    return vector


def _load_bulk_distances(path: Path) -> dict[str, float]:
    with Path(path).open(encoding="utf-8") as bulk_file:
        distances = json.load(bulk_file)
    if not isinstance(distances, dict) or not distances:
        raise ValueError("Bulk distance JSON must contain a non-empty object")

    parsed_distances = {}
    for element, distance in distances.items():
        if (
            not isinstance(element, str)
            or not element
            or isinstance(distance, bool)
            or not isinstance(distance, (int, float))
            or not np.isfinite(distance)
            or distance <= 0
        ):
            raise ValueError(
                "Bulk distance JSON must map element symbols to positive finite numbers"
            )
        parsed_distances[element] = float(distance)
    return parsed_distances


def _write_xyz(
    output_path: Path,
    elements: list[str],
    coords: np.ndarray,
    source_comment: str,
) -> None:
    source_comment = re.sub(
        r'(?<!\S)Properties=(?:"[^"]*"|\'[^\']*\'|\S+)',
        "",
        source_comment,
    ).strip()
    comment_parts = [f'Properties="{_PROPERTIES}"']
    if source_comment:
        comment_parts.append(source_comment)

    with output_path.open("w", encoding="utf-8") as output_file:
        output_file.write(f"{len(elements)}\n")
        output_file.write(" ".join(comment_parts) + "\n")
        for element, position in zip(elements, coords):
            x, y, z = position
            output_file.write(f"{element} {x:.10g} {y:.10g} {z:.10g}\n")


def find_adsorption_sites(
    elements: list[str],
    coords: np.ndarray,
    cutoff: float,
    site_cn_cutoff: int,
    dbulk: dict[str, float],
) -> list[AdsorptionSite]:
    """Find all supported adsorption sites and annotate SGCN and chemical environment."""

    def make_site(type_name, position, atom_indices, sgcn) -> AdsorptionSite:
        indices = tuple(int(index) for index in atom_indices)
        return AdsorptionSite(
            type_name,
            position,
            indices,
            float(sgcn),
            _atom_composition(indices, elements),
        )

    coordination = coordination_number(coords, cutoff)
    atop_positions, atop_gcns = nanoalloy_agcn_calculator(
        elements, coords, cutoff, dbulk, thr_cn=site_cn_cutoff
    )
    atop_indices = np.flatnonzero(coordination < site_cn_cutoff)
    sites = [
        make_site("atop", position, (index,), sgcn)
        for index, position, sgcn in zip(atop_indices, atop_positions, atop_gcns)
    ]

    bridge_positions, bridge_pairs, bridge_gcns = bridge_gcn(
        elements, coords, cutoff, site_cn_cutoff, dbulk
    )
    sites.extend(
        make_site("bridge", position, pair, sgcn)
        for position, pair, sgcn in zip(
            bridge_positions, bridge_pairs, bridge_gcns
        )
    )

    three_positions, triplets, three_gcns = three_hollow_gcn(
        elements, coords, cutoff, site_cn_cutoff, dbulk
    )
    sites.extend(
        make_site("three-hollow", position, triplet, sgcn)
        for position, triplet, sgcn in zip(
            three_positions, triplets, three_gcns
        )
    )

    four_positions, fourplets, four_gcns = four_hollow_gcn(
        elements, coords, cutoff, site_cn_cutoff, dbulk
    )
    sites.extend(
        make_site("four-hollow", position, fourplet, sgcn)
        for position, fourplet, sgcn in zip(
            four_positions, fourplets, four_gcns
        )
    )
    return sites


def _site_direction(
    site: AdsorptionSite,
    coords: np.ndarray,
    cutoff: float,
) -> np.ndarray:
    if site.type_name in ("atop", "bridge"):
        return locally_normal_direction(coords, site.position, cutoff)
    if site.type_name == "three-hollow":
        return triplet_normal(coords, list(site.atom_indices), cutoff)
    if site.type_name == "four-hollow":
        return fourplet_normal(coords, list(site.atom_indices), cutoff)
    raise ValueError(f"Unknown adsorption site type: {site.type_name}")


def _write_site_markers(
    output_path: Path,
    elements: list[str],
    coords: np.ndarray,
    sites: list[AdsorptionSite],
    source_comment: str,
    atom_lae_classifications: dict[int, str] | None = None,
) -> None:
    source_comment = re.sub(
        r'(?<!\S)Properties=(?:"[^"]*"|\'[^\']*\'|\S+)',
        "",
        source_comment,
    ).strip()
    properties = (
        "species:S:1:pos:R:3:surface_lae_classification:S:1:"
        "lae_classification_number:I:1:adsorption_site_type:I:1:sgcn:R:1:"
        "site_id:I:1:chemical_environment:S:1"
    )
    lae_codes = ",".join(
        f"{name}={code}" for name, code in _LAE_CLASSIFICATION_CODES.items()
    )
    site_codes = ",".join(
        f"{name}={code}" for name, code in _SITE_TYPES.items()
    )
    comment_parts = [
        f'Properties="{properties}"',
        f'adsorption_site_type_codes="original=-1,{site_codes}"',
        f'lae_classification_codes="{lae_codes}"',
    ]
    if source_comment:
        comment_parts.append(source_comment)

    with output_path.open("w", encoding="utf-8") as output_file:
        output_file.write(f"{len(elements) + len(sites)}\n")
        output_file.write(" ".join(comment_parts) + "\n")
        for atom_id, (element, position) in enumerate(zip(elements, coords)):
            x, y, z = position
            classification = (atom_lae_classifications or {}).get(atom_id, "NA")
            code = _LAE_CLASSIFICATION_CODES.get(classification, -1)
            output_file.write(
                f"{element} {x:.10g} {y:.10g} {z:.10g} "
                f"{classification} {code} -1 nan -1 NA\n"
            )
        for site_id, site in enumerate(sites):
            x, y, z = site.position
            output_file.write(
                f"X {x:.10g} {y:.10g} {z:.10g} "
                f"NA -1 {_SITE_TYPES[site.type_name]} {site.sgcn:.10g} "
                f"{site_id} {site.chemical_environment}\n"
            )


def add_molecule_from_files(
    structure_path: Path,
    molecule_path: Path,
    output_path: Path,
    site: np.ndarray,
    direction: np.ndarray,
    distance: float,
    anchor_index: int = 0,
    theta: float = 0.0,
    phi: float = 0.0,
) -> Path:
    """Load two XYZ files, place the molecule, and write the combined extxyz."""
    structure_path = Path(structure_path)
    molecule_path = Path(molecule_path)
    output_path = Path(output_path)
    if output_path.resolve() in {
        structure_path.resolve(),
        molecule_path.resolve(),
    }:
        raise ValueError("Output must not overwrite either input file")

    structure_elements, structure_coords = read_xyz(structure_path)
    molecule_elements, molecule_coords = read_xyz(molecule_path)
    if not 0 <= anchor_index < len(molecule_elements):
        raise ValueError(
            f"Anchor atom index must be between 0 and {len(molecule_elements) - 1}"
        )

    site = np.asarray(site, dtype=float)
    direction = np.asarray(direction, dtype=float)
    if site.shape != (3,) or not np.all(np.isfinite(site)):
        raise ValueError("Site must contain three finite coordinates")
    if (
        direction.shape != (3,)
        or not np.all(np.isfinite(direction))
        or np.linalg.norm(direction) == 0
    ):
        raise ValueError("Direction must be a non-zero vector of three finite values")
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("Distance must be a positive finite number")
    if not np.isfinite(theta) or not np.isfinite(phi):
        raise ValueError("Theta and phi must be finite angles in radians")

    molecule_coords = molecule_coords - molecule_coords[anchor_index]
    elements, coords = add_molecule(
        structure_elements,
        structure_coords,
        site,
        direction,
        distance,
        molecule_elements,
        molecule_coords,
        theta=theta,
        phi=phi,
    )
    with structure_path.open(encoding="utf-8") as structure_file:
        next(structure_file)
        source_comment = structure_file.readline().strip()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_xyz(output_path, elements, coords, source_comment)
    return output_path


def launch_gui() -> None:
    try:
        from PySide6.QtCore import QEvent, QObject, Qt, QThread, QTimer, Signal
        from PySide6.QtWidgets import (
            QApplication,
            QButtonGroup,
            QCheckBox,
            QComboBox,
            QFileDialog,
            QFormLayout,
            QGridLayout,
            QGroupBox,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QMainWindow,
            QMessageBox,
            QPushButton,
            QRadioButton,
            QSlider,
            QSplitter,
            QTableWidget,
            QTableWidgetItem,
            QVBoxLayout,
            QWidget,
        )
        import pyvista as pv
        from pyvistaqt import QtInteractor
    except ImportError as exc:
        raise ImportError(
            "The adsorption-site GUI requires the 'gui' extra: "
            "PySide6, pyvista, and pyvistaqt. "
            "Install with: pip install \"snow[gui]\""
        ) from exc

    class _SiteWorker(QObject):
        finished = Signal(object, object)
        failed = Signal(str)

        def __init__(
            self,
            elements,
            coords,
            cutoff,
            site_cn_cutoff,
            surface_cn_cutoff,
            dbulk,
        ):
            super().__init__()
            self._elements = elements
            self._coords = coords
            self._cutoff = cutoff
            self._site_cn_cutoff = site_cn_cutoff
            self._surface_cn_cutoff = surface_cn_cutoff
            self._dbulk = dbulk

        def run(self) -> None:
            try:
                analysis = surface_lae(
                    self._elements,
                    self._coords,
                    self._cutoff,
                    self._surface_cn_cutoff,
                )
                classifications = {
                    atom["index"]: atom["classification"]
                    for atom in analysis["surface_atom_analysis"]
                }
                result = find_adsorption_sites(
                    self._elements,
                    self._coords,
                    self._cutoff,
                    self._site_cn_cutoff,
                    self._dbulk,
                )
            except Exception as exc:
                self.failed.emit(str(exc))
                return
            self.finished.emit(result, classifications)

    class _NumericItem(QTableWidgetItem):
        def __init__(self, text: str, value: float | tuple | str):
            super().__init__(text)
            self._value = value

        def __lt__(self, other: QTableWidgetItem) -> bool:
            if isinstance(other, _NumericItem):
                return self._value < other._value
            return super().__lt__(other)

    class MainWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("Adsorption site viewer and molecule placement")
            self.resize(1650, 980)

            self.structure_elements: list[str] = []
            self.structure_coords = np.empty((0, 3))
            self.display_elements: list[str] = []
            self.display_coords = np.empty((0, 3))
            self.sites: list[AdsorptionSite] = []
            self.atom_lae_classifications: dict[int, str] = {}
            self.selected_site_index: int | None = None
            self.placed_site_indices: set[int] = set()
            self.source_comment = ""
            self.loaded_structure: Path | None = None
            self.saved_output_path: Path | None = None
            self.visible_site_indices: list[int] = []

            self._atom_actor = None
            self._site_actor = None
            self._selection_actor = None
            self._label_actor = None
            self._worker_thread: QThread | None = None
            self._worker: _SiteWorker | None = None
            self._updating_table = False
            self._updating_filter = False

            self._build_ui()
            self.plotter.interactor.installEventFilter(self)
            self._connect_signals()
            self._set_direction_enabled(False)
            self.refresh_filter_options()
            self.status_label.setText(
                "Open a structure, set analysis parameters, and compute sites."
            )

        def _build_ui(self) -> None:
            central = QWidget()
            self.setCentralWidget(central)
            root_layout = QVBoxLayout(central)

            splitter = QSplitter(Qt.Horizontal)
            root_layout.addWidget(splitter, 1)

            self.plotter = QtInteractor(central)
            self.plotter.set_background("white")
            self.plotter.show_axes()
            splitter.addWidget(self.plotter.interactor)

            controls = QWidget()
            controls_layout = QVBoxLayout(controls)
            controls_layout.setContentsMargins(6, 6, 6, 6)
            splitter.addWidget(controls)
            splitter.setStretchFactor(0, 3)
            splitter.setStretchFactor(1, 2)

            structure_box = QGroupBox("Structure and site analysis")
            structure_layout = QGridLayout(structure_box)
            controls_layout.addWidget(structure_box)

            self.structure_edit = QLineEdit()
            self.cutoff_edit = QLineEdit("3.0")
            self.cn_edit = QLineEdit("9")
            self.surface_cn_edit = QLineEdit("9")
            self.dbulk_edit = QLineEdit()
            self.structure_btn = QPushButton("Open...")
            self.dbulk_btn = QPushButton("Browse JSON...")
            self.compute_btn = QPushButton("Compute sites")

            structure_layout.addWidget(QLabel("Structure XYZ/extxyz"), 0, 0)
            structure_layout.addWidget(self.structure_edit, 0, 1, 1, 3)
            structure_layout.addWidget(self.structure_btn, 0, 4)
            structure_layout.addWidget(QLabel("Neighbor cutoff (Å)"), 1, 0)
            structure_layout.addWidget(self.cutoff_edit, 1, 1)
            structure_layout.addWidget(QLabel("Site atom CN threshold"), 1, 2)
            structure_layout.addWidget(self.cn_edit, 1, 3)
            structure_layout.addWidget(self.compute_btn, 1, 4)
            structure_layout.addWidget(QLabel("Bulk nn distances (JSON, Å)"), 2, 0)
            structure_layout.addWidget(self.dbulk_edit, 2, 1, 1, 3)
            structure_layout.addWidget(self.dbulk_btn, 2, 4)
            structure_layout.addWidget(QLabel("Surface atom CN threshold"), 3, 0)
            structure_layout.addWidget(self.surface_cn_edit, 3, 1)
            structure_layout.setColumnStretch(1, 1)
            structure_layout.setColumnStretch(3, 1)

            viewer_box = QGroupBox("View")
            viewer_layout = QGridLayout(viewer_box)
            controls_layout.addWidget(viewer_box)
            viewer_layout.addWidget(QLabel("Atom radius"), 0, 0)
            self.radius_slider = QSlider(Qt.Horizontal)
            self.radius_slider.setRange(2, 60)
            self.radius_slider.setValue(12)
            viewer_layout.addWidget(self.radius_slider, 0, 1)
            self.radius_value = QLabel("12")
            viewer_layout.addWidget(self.radius_value, 0, 2)
            viewer_layout.addWidget(QLabel("Site radius"), 1, 0)
            self.site_radius_slider = QSlider(Qt.Horizontal)
            self.site_radius_slider.setRange(2, 60)
            self.site_radius_slider.setValue(10)
            viewer_layout.addWidget(self.site_radius_slider, 1, 1)
            self.site_radius_value = QLabel("10")
            viewer_layout.addWidget(self.site_radius_value, 1, 2)

            sites_box = QGroupBox("Adsorption sites")
            sites_layout = QVBoxLayout(sites_box)
            controls_layout.addWidget(sites_box, 1)

            sites_top = QGridLayout()
            sites_layout.addLayout(sites_top)
            sites_top.addWidget(QLabel("Browse by"), 0, 0)
            self.selection_mode_combo = QComboBox()
            self.selection_mode_combo.addItems(_SELECTION_MODES)
            sites_top.addWidget(self.selection_mode_combo, 0, 1)
            sites_top.addWidget(QLabel("Filter"), 0, 2)
            self.filter_combo = QComboBox()
            self.filter_combo.addItems(["All", *_SITE_TYPES.keys()])
            sites_top.addWidget(self.filter_combo, 0, 3)
            self.annotate_check = QCheckBox("Annotate SGCN (slow, capped)")
            self.annotate_check.setChecked(False)
            sites_top.addWidget(self.annotate_check, 1, 0, 1, 3)
            sites_top.setColumnStretch(3, 1)

            self.site_table = QTableWidget(0, 6)
            self.site_table.setHorizontalHeaderLabels(
                [
                    "Type",
                    "SGCN",
                    "Position (Å)",
                    "Atoms",
                    "Neighbours",
                    "Surface LAE",
                ]
            )
            self.site_table.setSelectionBehavior(QTableWidget.SelectRows)
            self.site_table.setSelectionMode(QTableWidget.SingleSelection)
            self.site_table.setEditTriggers(QTableWidget.NoEditTriggers)
            self.site_table.setSortingEnabled(True)
            self.site_table.verticalHeader().setVisible(False)
            self.site_table.horizontalHeader().setStretchLastSection(True)
            sites_layout.addWidget(self.site_table, 1)

            molecule_box = QGroupBox("Molecule")
            molecule_layout = QGridLayout(molecule_box)
            controls_layout.addWidget(molecule_box)

            self.file_radio = QRadioButton("From XYZ/extxyz")
            self.atom_radio = QRadioButton("Single atom")
            self.file_radio.setChecked(True)
            self.mode_group = QButtonGroup(self)
            self.mode_group.addButton(self.file_radio)
            self.mode_group.addButton(self.atom_radio)
            self.molecule_edit = QLineEdit()
            self.molecule_btn = QPushButton("Browse...")
            self.element_edit = QLineEdit("H")
            self.anchor_edit = QLineEdit("0")
            self.distance_edit = QLineEdit("2.0")
            self.theta_edit = QLineEdit("0.0")
            self.phi_edit = QLineEdit("0.0")
            self.manual_dir_check = QCheckBox("Override automatic outward direction")
            self.dir_x = QLineEdit("0")
            self.dir_y = QLineEdit("0")
            self.dir_z = QLineEdit("1")

            molecule_layout.addWidget(self.file_radio, 0, 0)
            molecule_layout.addWidget(self.molecule_edit, 0, 1, 1, 3)
            molecule_layout.addWidget(self.molecule_btn, 0, 4)
            molecule_layout.addWidget(self.atom_radio, 1, 0)
            molecule_layout.addWidget(QLabel("Element"), 1, 1)
            molecule_layout.addWidget(self.element_edit, 1, 2)
            molecule_layout.addWidget(QLabel("Anchor index (0-based)"), 2, 0)
            molecule_layout.addWidget(self.anchor_edit, 2, 1)
            molecule_layout.addWidget(QLabel("Distance (Å)"), 2, 2)
            molecule_layout.addWidget(self.distance_edit, 2, 3)
            molecule_layout.addWidget(QLabel("Theta / phi (radians)"), 3, 0)
            molecule_layout.addWidget(self.theta_edit, 3, 1)
            molecule_layout.addWidget(self.phi_edit, 3, 2)
            molecule_layout.addWidget(self.manual_dir_check, 4, 0, 1, 3)
            dir_row = QHBoxLayout()
            dir_row.addWidget(QLabel("x"))
            dir_row.addWidget(self.dir_x)
            dir_row.addWidget(QLabel("y"))
            dir_row.addWidget(self.dir_y)
            dir_row.addWidget(QLabel("z"))
            dir_row.addWidget(self.dir_z)
            molecule_layout.addLayout(dir_row, 5, 0, 1, 5)
            molecule_layout.setColumnStretch(1, 1)
            molecule_layout.setColumnStretch(3, 1)

            output_box = QGroupBox("Output")
            output_layout = QHBoxLayout(output_box)
            controls_layout.addWidget(output_box)
            self.output_edit = QLineEdit()
            self.output_btn = QPushButton("Browse...")
            output_layout.addWidget(QLabel("Output extxyz"))
            output_layout.addWidget(self.output_edit, 1)
            output_layout.addWidget(self.output_btn)

            actions = QHBoxLayout()
            controls_layout.addLayout(actions)
            self.export_btn = QPushButton("Export site markers")
            self.place_btn = QPushButton("Place molecule at selected site")
            actions.addWidget(self.export_btn)
            actions.addStretch(1)
            actions.addWidget(self.place_btn)

            self.status_label = QLabel()
            self.status_label.setWordWrap(True)
            root_layout.addWidget(self.status_label)

        def _connect_signals(self) -> None:
            self.structure_btn.clicked.connect(self.open_structure)
            self.dbulk_btn.clicked.connect(self.browse_bulk)
            self.compute_btn.clicked.connect(self.compute_sites)
            self.export_btn.clicked.connect(self.export_site_markers)
            self.place_btn.clicked.connect(self.place_molecule)
            self.output_btn.clicked.connect(self.browse_output)
            self.molecule_btn.clicked.connect(self.browse_molecule)
            self.selection_mode_combo.currentTextChanged.connect(
                lambda _text: self.refresh_filter_options()
            )
            self.filter_combo.currentTextChanged.connect(self.refresh_site_table)
            self.site_table.itemSelectionChanged.connect(self._on_table_selection)
            self.manual_dir_check.toggled.connect(self._set_direction_enabled)
            self.annotate_check.toggled.connect(self._update_site_actor)
            self.radius_slider.valueChanged.connect(self._on_radius_changed)
            self.site_radius_slider.valueChanged.connect(self._on_site_radius_changed)
            self._radius_timer = QTimer(self)
            self._radius_timer.setSingleShot(True)
            self._radius_timer.timeout.connect(self._render_atoms)
            self._site_radius_timer = QTimer(self)
            self._site_radius_timer.setSingleShot(True)
            self._site_radius_timer.timeout.connect(self._update_site_actor)

        def eventFilter(self, watched, event) -> bool:
            if (
                watched is self.plotter.interactor
                and event.type() == QEvent.Type.MouseButtonPress
                and event.button() == Qt.LeftButton
            ):
                try:
                    position = event.position()
                except AttributeError:
                    position = event.pos()
                self._pick_from_click(position.x(), position.y())
            return False

        def _project_to_display(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            points = np.asarray(points, dtype=float)
            render_size = self.plotter.render_window.GetSize()
            render_width, render_height = float(render_size[0]), float(render_size[1])
            viewport = self.plotter.renderer.GetViewport()
            viewport_left, viewport_bottom, viewport_right, viewport_top = viewport
            viewport_width = (viewport_right - viewport_left) * render_width
            viewport_height = (viewport_top - viewport_bottom) * render_height
            if viewport_width <= 0 or viewport_height <= 0:
                viewport_width, viewport_height = render_width, render_height
                viewport_left, viewport_bottom = 0.0, 0.0

            camera = self.plotter.renderer.GetActiveCamera()
            clipping_range = camera.GetClippingRange()
            matrix = camera.GetCompositeProjectionTransformMatrix(
                viewport_width / viewport_height,
                clipping_range[0],
                clipping_range[1],
            )
            transform = np.array(
                [[matrix.GetElement(row, col) for col in range(4)] for row in range(4)],
                dtype=float,
            )
            homogeneous = np.column_stack(
                [points, np.ones(len(points), dtype=float)]
            )
            projected = homogeneous @ transform.T
            valid = projected[:, 3] > 0
            normalized = projected[:, :3] / np.where(
                valid[:, None], projected[:, 3:4], 1.0
            )
            screen_x = viewport_left * render_width + (normalized[:, 0] + 1.0) * viewport_width / 2.0
            screen_y = viewport_bottom * render_height + (normalized[:, 1] + 1.0) * viewport_height / 2.0
            return np.column_stack([screen_x, screen_y]), valid

        def _pick_from_click(self, widget_x: float, widget_y: float) -> None:
            if not self.visible_site_indices:
                return

            widget_width = max(1, self.plotter.interactor.width())
            widget_height = max(1, self.plotter.interactor.height())
            render_size = self.plotter.render_window.GetSize()
            render_width, render_height = render_size
            click_x = float(widget_x) * render_width / widget_width
            click_y = render_height - float(widget_y) * render_height / widget_height

            candidate_points = []
            candidate_owners = []
            for site_index in self.visible_site_indices:
                site = self.sites[site_index]
                candidate_points.append(np.asarray(site.position, dtype=float))
                candidate_owners.append(site_index)
                for atom_index in site.atom_indices:
                    if 0 <= atom_index < len(self.display_coords):
                        candidate_points.append(
                            np.asarray(self.display_coords[atom_index], dtype=float)
                        )
                        candidate_owners.append(site_index)

            candidates = np.asarray(candidate_points, dtype=float)
            screen_points, valid = self._project_to_display(candidates)
            distances = np.linalg.norm(screen_points - np.array([click_x, click_y]), axis=1)
            distances[~valid] = np.inf
            nearest = int(np.argmin(distances))
            if not np.isfinite(distances[nearest]):
                return

            threshold = max(
                12.0,
                float(self.radius_slider.value()),
                float(self.site_radius_slider.value()),
            )
            if distances[nearest] > threshold:
                return

            self.selected_site_index = candidate_owners[nearest]
            self._restore_selection()
            self._update_selection_actor()

        def _set_direction_enabled(self, enabled: bool) -> None:
            for widget in (self.dir_x, self.dir_y, self.dir_z):
                widget.setEnabled(enabled)

        def _on_radius_changed(self, value: int) -> None:
            self.radius_value.setText(str(value))
            self._radius_timer.start(80)

        def _on_site_radius_changed(self, value: int) -> None:
            self.site_radius_value.setText(str(value))
            self._site_radius_timer.start(80)

        def _error(self, title: str, message: str) -> None:
            QMessageBox.critical(self, title, message)

        def _info_status(self, message: str) -> None:
            self.status_label.setText(message)

        def open_structure(self) -> None:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Open XYZ/extxyz structure",
                str(Path.home()),
                "XYZ and extxyz files (*.xyz *.extxyz);;All files (*)",
            )
            if not path:
                return
            structure_path = Path(path)
            try:
                elements, coords = read_xyz(structure_path)
                with structure_path.open(encoding="utf-8") as structure_file:
                    next(structure_file)
                    source_comment = structure_file.readline().strip()
            except (OSError, ValueError, IndexError) as exc:
                self._error("Could not open structure", str(exc))
                return

            self.structure_edit.setText(str(structure_path))
            self.output_edit.setText(
                str(structure_path.with_name(f"{structure_path.stem}_adsorbed.extxyz"))
            )
            self.structure_elements = elements
            self.structure_coords = coords
            self.display_elements = elements.copy()
            self.display_coords = coords.copy()
            self.sites = []
            self.atom_lae_classifications = {}
            self.placed_site_indices = set()
            self.selected_site_index = None
            self.visible_site_indices = []
            self.source_comment = source_comment
            self.loaded_structure = structure_path
            self.saved_output_path = None
            self.refresh_filter_options()
            self._render_atoms(reset_camera=True)
            self._update_site_actor()
            self._info_status(
                f"Loaded {len(elements)} atoms. Set analysis parameters and compute sites."
            )

        def browse_bulk(self) -> None:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Select bulk nearest-neighbor distance JSON",
                str(Path.home()),
                "JSON files (*.json);;All files (*)",
            )
            if not path:
                return
            try:
                distances = _load_bulk_distances(Path(path))
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                self._error("Could not load bulk distances", str(exc))
                return
            self.dbulk_edit.setText(path)
            self._info_status("Loaded bulk distances for " + ", ".join(sorted(distances)))

        def browse_molecule(self) -> None:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Open molecule XYZ/extxyz",
                str(Path.home()),
                "XYZ and extxyz files (*.xyz *.extxyz);;All files (*)",
            )
            if not path:
                return
            self.molecule_edit.setText(path)
            self.file_radio.setChecked(True)

        def browse_output(self) -> None:
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Save adsorbed structure",
                self.output_edit.text() or str(Path.home() / "adsorbed.extxyz"),
                "Extended XYZ files (*.extxyz);;XYZ files (*.xyz);;All files (*)",
            )
            if path:
                self.output_edit.setText(path)

        def refresh_filter_options(self) -> None:
            previous = self.filter_combo.currentText()
            if self.selection_mode_combo.currentText() == "Neighbour composition":
                values = sorted({site.chemical_ordering for site in self.sites})
            else:
                values = list(_SITE_TYPES)
            options = ["All", *values]
            self.filter_combo.blockSignals(True)
            self.filter_combo.clear()
            self.filter_combo.addItems(options)
            self.filter_combo.setCurrentText(previous if previous in options else "All")
            self.filter_combo.blockSignals(False)
            self.refresh_site_table()

        def _active_site_indices(self) -> list[int]:
            selected = self.filter_combo.currentText()
            if self.selection_mode_combo.currentText() == "Neighbour composition":
                matches = lambda site: site.chemical_ordering == selected
            else:
                matches = lambda site: site.type_name == selected
            return [
                index
                for index, site in enumerate(self.sites)
                if index not in self.placed_site_indices
                and (selected == "All" or matches(site))
            ]

        def refresh_site_table(self) -> None:
            self._updating_table = True
            try:
                indices = self._active_site_indices()
                self.visible_site_indices = indices
                self.site_table.setSortingEnabled(False)
                self.site_table.setRowCount(len(indices))
                for row, index in enumerate(indices):
                    site = self.sites[index]
                    type_item = QTableWidgetItem(site.type_name)
                    type_item.setData(Qt.UserRole, index)
                    sgcn_item = _NumericItem(f"{site.sgcn:.4f}", float(site.sgcn))
                    pos = ", ".join(f"{value:.2f}" for value in site.position)
                    pos_item = _NumericItem(pos, tuple(float(v) for v in site.position))
                    atoms = ", ".join(str(atom_index) for atom_index in site.atom_indices)
                    atoms_item = _NumericItem(atoms, tuple(site.atom_indices))
                    self.site_table.setItem(row, 0, type_item)
                    self.site_table.setItem(row, 1, sgcn_item)
                    self.site_table.setItem(row, 2, pos_item)
                    self.site_table.setItem(row, 3, atoms_item)
                    self.site_table.setItem(
                        row,
                        4,
                        _NumericItem(site.chemical_ordering, site.chemical_ordering),
                    )
                    self.site_table.setItem(
                        row,
                        5,
                        _NumericItem(
                            site.surface_lae_classification,
                            site.surface_lae_classification,
                        ),
                    )
                self.site_table.setSortingEnabled(True)
                self._restore_selection()
            finally:
                self._updating_table = False
            self._update_site_actor()

        def _restore_selection(self) -> None:
            if self.selected_site_index is None:
                self.site_table.clearSelection()
                return
            for row in range(self.site_table.rowCount()):
                item = self.site_table.item(row, 0)
                if item and item.data(Qt.UserRole) == self.selected_site_index:
                    self.site_table.selectRow(row)
                    return
            self.selected_site_index = None
            self.site_table.clearSelection()

        def _on_table_selection(self) -> None:
            if self._updating_table:
                return
            rows = self.site_table.selectionModel().selectedRows()
            if not rows:
                self.selected_site_index = None
            else:
                item = self.site_table.item(rows[0].row(), 0)
                self.selected_site_index = None if item is None else item.data(Qt.UserRole)
            self._update_selection_actor()

        def _element_color(self, element: str) -> tuple[float, float, float]:
            colors = {
                "H": (0.90, 0.90, 0.90),
                "C": (0.25, 0.25, 0.25),
                "N": (0.20, 0.35, 0.90),
                "O": (0.85, 0.20, 0.20),
                "S": (0.90, 0.78, 0.20),
                "Au": (0.90, 0.70, 0.15),
                "Ag": (0.75, 0.78, 0.82),
                "Pt": (0.82, 0.82, 0.84),
                "Pd": (0.45, 0.55, 0.65),
                "Cu": (0.80, 0.50, 0.20),
                "Ni": (0.35, 0.70, 0.45),
                "Fe": (0.80, 0.40, 0.20),
            }
            if element in colors:
                return colors[element]
            rng = np.random.default_rng(abs(hash(element)) % (2**32))
            return tuple(float(v) for v in rng.uniform(0.25, 0.9, size=3))

        def _render_atoms(self, reset_camera: bool = False) -> None:
            if self._atom_actor is not None:
                try:
                    self.plotter.remove_actor(self._atom_actor, reset_camera=False)
                except Exception:
                    pass
                self._atom_actor = None
            if len(self.display_coords) == 0:
                self.plotter.render()
                return

            mesh = pv.PolyData(np.asarray(self.display_coords, dtype=float))
            colors = np.asarray(
                [self._element_color(el) for el in self.display_elements],
                dtype=float,
            )
            mesh["rgb"] = (colors * 255).astype(np.uint8)
            self._atom_actor = self.plotter.add_mesh(
                mesh,
                scalars="rgb",
                rgb=True,
                render_points_as_spheres=True,
                point_size=float(self.radius_slider.value()),
                name="atoms",
                reset_camera=reset_camera,
                pickable=True,
            )
            if reset_camera:
                self.plotter.reset_camera()
            self.plotter.render()

        def _clear_site_actors(self) -> None:
            for attr in ("_site_actor", "_selection_actor", "_label_actor"):
                actor = getattr(self, attr)
                if actor is not None:
                    try:
                        self.plotter.remove_actor(actor, reset_camera=False)
                    except Exception:
                        pass
                    setattr(self, attr, None)
            try:
                self.plotter.remove_scalar_bar()
            except Exception:
                pass

        def _update_site_actor(self) -> None:
            self._clear_site_actors()
            if not self.visible_site_indices:
                self.plotter.render()
                return

            points = np.asarray(
                [self.sites[i].position for i in self.visible_site_indices],
                dtype=float,
            )
            sgcn = np.asarray(
                [self.sites[i].sgcn for i in self.visible_site_indices],
                dtype=float,
            )
            mesh = pv.PolyData(points)
            mesh["sgcn"] = sgcn
            self._site_actor = self.plotter.add_mesh(
                mesh,
                scalars="sgcn",
                cmap="viridis",
                render_points_as_spheres=True,
                point_size=float(self.site_radius_slider.value()),
                opacity=0.95,
                name="sites",
                reset_camera=False,
                scalar_bar_args={"title": "SGCN"},
                pickable=True,
            )

            if self.annotate_check.isChecked():
                max_labels = 200
                indices = list(range(len(self.visible_site_indices)))
                if len(indices) > max_labels:
                    step = max(1, len(indices) // max_labels)
                    indices = indices[::step]
                    self._info_status(
                        f"Showing labels for {len(indices)} of {len(self.visible_site_indices)} visible sites."
                    )
                labels = [f"{self.visible_site_indices[i]}:{sgcn[i]:.2f}" for i in indices]
                label_points = points[indices]
                try:
                    self._label_actor = self.plotter.add_point_labels(
                        label_points,
                        labels,
                        point_size=1,
                        font_size=10,
                        always_visible=False,
                        shape_opacity=0.0,
                        name="site_labels",
                        reset_camera=False,
                    )
                except Exception:
                    self._label_actor = None

            self._update_selection_actor(render=False)
            self.plotter.render()

        def _update_selection_actor(self, render: bool = True) -> None:
            if self._selection_actor is not None:
                try:
                    self.plotter.remove_actor(self._selection_actor, reset_camera=False)
                except Exception:
                    pass
                self._selection_actor = None
            if self.selected_site_index is not None and self.selected_site_index in self.visible_site_indices:
                pos = np.asarray(self.sites[self.selected_site_index].position, dtype=float)
                mesh = pv.PolyData(np.array([pos]))
                self._selection_actor = self.plotter.add_mesh(
                    mesh,
                    color="red",
                    render_points_as_spheres=True,
                    point_size=max(float(self.site_radius_slider.value()) + 4.0, 8.0),
                    name="selected_site",
                    reset_camera=False,
                )
            if render:
                self.plotter.render()

        def compute_sites(self) -> None:
            try:
                structure_path = Path(self.structure_edit.text().strip())
                if not structure_path.is_file():
                    raise ValueError("Open an existing XYZ/extxyz structure first")
                cutoff = float(self.cutoff_edit.text())
                site_cn_cutoff = int(self.cn_edit.text())
                surface_cn_cutoff = int(self.surface_cn_edit.text())
                dbulk_path = Path(self.dbulk_edit.text().strip())
                if not dbulk_path.is_file():
                    raise ValueError("Select a bulk nearest-neighbor JSON file")
                dbulk = _load_bulk_distances(dbulk_path)
                if (
                    not np.isfinite(cutoff)
                    or cutoff <= 0
                    or site_cn_cutoff < 1
                    or surface_cn_cutoff < 1
                ):
                    raise ValueError("Cutoff and CN thresholds must be positive")
                structure_elements, structure_coords = read_xyz(structure_path)
                with structure_path.open(encoding="utf-8") as structure_file:
                    next(structure_file)
                    source_comment = structure_file.readline().strip()
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                self._error("Could not read structure", str(exc))
                return

            self._info_status("Computing atop, bridge, and hollow sites...")
            self.compute_btn.setEnabled(False)

            thread = QThread(self)
            worker = _SiteWorker(
                structure_elements,
                structure_coords,
                cutoff,
                site_cn_cutoff,
                surface_cn_cutoff,
                dbulk,
            )
            worker.moveToThread(thread)
            thread.started.connect(worker.run)

            def on_done(
                found_sites: list[AdsorptionSite],
                classifications: dict[int, str],
            ) -> None:
                self.sites = found_sites
                self.atom_lae_classifications = classifications
                self.structure_elements = structure_elements
                self.structure_coords = structure_coords
                self.display_elements = structure_elements.copy()
                self.display_coords = structure_coords.copy()
                self.placed_site_indices = set()
                self.loaded_structure = structure_path
                self.saved_output_path = None
                self.source_comment = source_comment
                self.selected_site_index = None
                self.output_edit.setText(
                    str(structure_path.with_name(f"{structure_path.stem}_adsorbed.extxyz"))
                )
                self.refresh_filter_options()
                self._render_atoms(reset_camera=True)
                self._update_site_actor()
                self.compute_btn.setEnabled(True)
                self._info_status(
                    f"Found {len(self.sites)} adsorption sites; "
                    f"classified {len(classifications)} surface atoms."
                )
                thread.quit()

            def on_error(message: str) -> None:
                self.compute_btn.setEnabled(True)
                self._info_status("Site calculation failed.")
                self._error("Could not compute sites", message)
                thread.quit()

            worker.finished.connect(on_done)
            worker.failed.connect(on_error)
            thread.finished.connect(worker.deleteLater)
            thread.finished.connect(thread.deleteLater)
            self._worker_thread = thread
            self._worker = worker
            thread.start()

        def export_site_markers(self) -> None:
            if not self.sites or self.loaded_structure is None:
                self._error("No sites", "Compute adsorption sites first.")
                return
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Export adsorption sites as fake atoms",
                str(self.loaded_structure.with_name(f"{self.loaded_structure.stem}_sites.extxyz")),
                "Extended XYZ files (*.extxyz)",
            )
            if not path:
                return
            output_path = Path(path)
            if output_path.resolve() == self.loaded_structure.resolve():
                self._error("Invalid output", "Do not overwrite the input structure.")
                return
            try:
                _write_site_markers(
                    output_path,
                    self.structure_elements,
                    self.structure_coords,
                    self.sites,
                    self.source_comment,
                    self.atom_lae_classifications,
                )
            except OSError as exc:
                self._error("Could not export sites", str(exc))
                return
            self._info_status(f"Exported site markers to {output_path}")

        def place_molecule(self) -> None:
            if self.selected_site_index is None:
                self._error("No site selected", "Select an adsorption site first.")
                return
            if self.loaded_structure is None:
                self._error("No structure", "Compute adsorption sites first.")
                return
            try:
                site = self.sites[self.selected_site_index]
                if self.file_radio.isChecked():
                    molecule_path = Path(self.molecule_edit.text().strip())
                    if not molecule_path.is_file():
                        raise ValueError("Select an existing molecule XYZ/extxyz file")
                    molecule_elements, molecule_coords = read_xyz(molecule_path)
                    anchor_index = int(self.anchor_edit.text())
                    if not 0 <= anchor_index < len(molecule_elements):
                        raise ValueError(
                            f"Anchor atom index must be between 0 and {len(molecule_elements) - 1}"
                        )
                    molecule_coords = molecule_coords - molecule_coords[anchor_index]
                else:
                    element = self.element_edit.text().strip()
                    if not re.fullmatch(r"[A-Z][a-z]?", element):
                        raise ValueError("Enter a valid single-element symbol")
                    molecule_elements = [element]
                    molecule_coords = np.zeros((1, 3))

                cutoff = float(self.cutoff_edit.text())
                if self.manual_dir_check.isChecked():
                    direction = _vector(
                        (self.dir_x.text(), self.dir_y.text(), self.dir_z.text()),
                        "Direction",
                    )
                else:
                    direction = _site_direction(site, self.structure_coords, cutoff)
                distance = float(self.distance_edit.text())
                theta = float(self.theta_edit.text())
                phi = float(self.phi_edit.text())
                if not np.isfinite(distance) or distance <= 0:
                    raise ValueError("Distance must be a positive finite number")
                if not np.isfinite(theta) or not np.isfinite(phi):
                    raise ValueError("Theta and phi must be finite angles in radians")
                if (
                    direction.shape != (3,)
                    or not np.all(np.isfinite(direction))
                    or np.linalg.norm(direction) == 0
                ):
                    raise ValueError("Direction must be a non-zero finite 3D vector")

                output_path = Path(self.output_edit.text().strip())
                if not output_path.name:
                    raise ValueError("Choose an output extxyz path")
                if output_path.resolve() == self.loaded_structure.resolve():
                    raise ValueError("Output must not overwrite the input structure")
                if (
                    self.file_radio.isChecked()
                    and output_path.resolve() == Path(self.molecule_edit.text().strip()).resolve()
                ):
                    raise ValueError("Output must not overwrite the molecule file")
                if (
                    output_path.exists()
                    and output_path.resolve() != self.saved_output_path
                    and QMessageBox.question(
                        self,
                        "Overwrite file?",
                        f"{output_path} already exists. Replace it?",
                    )
                    != QMessageBox.Yes
                ):
                    return

                self.display_elements, self.display_coords = add_molecule(
                    self.display_elements,
                    self.display_coords,
                    site.position,
                    direction,
                    distance,
                    molecule_elements,
                    molecule_coords,
                    theta=theta,
                    phi=phi,
                )
                output_path.parent.mkdir(parents=True, exist_ok=True)
                _write_xyz(
                    output_path,
                    self.display_elements,
                    self.display_coords,
                    self.source_comment,
                )
                self.saved_output_path = output_path.resolve()
            except (OSError, ValueError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
                self._error("Could not place molecule", str(exc))
                return

            self.placed_site_indices.add(self.selected_site_index)
            self.selected_site_index = None
            self.refresh_site_table()
            self._render_atoms(reset_camera=False)
            self._update_site_actor()
            self._info_status(f"Molecule added. Current structure saved to {output_path}")

        def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
            try:
                self.plotter.close()
            except Exception:
                pass
            super().closeEvent(event)

    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication([])
    window = MainWindow()
    window.show()
    if owns_app:
        app.exec()


if __name__ == "__main__":
    launch_gui()
