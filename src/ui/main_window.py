import numpy as np
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut
import pyqtgraph as pg
from pathlib import Path

from ..core.dicom_io import (
    extract_dicom_metadata,
    extract_intensity_image,
    load_dicom,
    save_modified_dicom,
    load_dicom_volume,
    anonymize_and_save_dicom_files, 
    next_image_set_dir,
    delete_image_set_dir, 
    list_image_set_names
)

from ..core.bradley_terry import (
    select_uncertainty_pair,
    evaluate_convergence, 
    record_pairwise_outcome,
    compute_bt_scores,
    load_bt_state_csv
    )

from pathlib import Path
from datetime import datetime
import json

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QLabel, QVBoxLayout, QInputDialog, QMessageBox, QStyle,
    QFileDialog, QCheckBox, QDialog, QLineEdit, QSpinBox, QDialogButtonBox)
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtCore import Qt



class DICOMViewBox(pg.ViewBox):
    """Custom ViewBox: Left-click drag = W/L, Right-click drag = Zoom, Wheel = Scroll Slices."""
    def __init__(self, image_view_ref, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.image_view_ref = image_view_ref
        self.start_min = 0.0
        self.start_max = 255.0
        self.start_center = 127.5
        self.start_width = 255.0

    def mouseDragEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            ev.accept()
            if ev.isStart():
                levels = self.image_view_ref.getLevels()
                if levels is not None and len(levels) == 2:
                    self.start_min, self.start_max = levels
                else:
                    self.start_min, self.start_max = 0.0, 255.0
                
                self.start_center = (self.start_max + self.start_min) / 2.0
                self.start_width = max(1.0, self.start_max - self.start_min)
            
            pos = ev.pos()
            start_pos = ev.buttonDownPos()
            dx = pos.x() - start_pos.x()
            dy = pos.y() - start_pos.y()
            
            width_scale = self.start_width / 400.0
            center_scale = self.start_width / 400.0
            
            new_width = max(1.0, self.start_width + dx * width_scale)
            new_center = self.start_center - dy * center_scale
            
            new_min = new_center - new_width / 2.0
            new_max = new_center + new_width / 2.0
            
            self.image_view_ref.setLevels(new_min, new_max)
        else:
            # Right-click drag handles zooming
            super().mouseDragEvent(ev)

    def wheelEvent(self, ev, axis=None):
        """Overrides mouse wheel zoom to loop through slices instead."""
        if self.image_view_ref.image is not None and self.image_view_ref.image.ndim == 3:
            num_slices = self.image_view_ref.image.shape[0]
            if num_slices > 1:
                # Handle PyQtGraph / Qt wheel event delta safely
                if hasattr(ev, 'angleDelta'):
                    dy = ev.angleDelta().y()
                elif hasattr(ev, 'delta'):
                    dy = ev.delta()
                else:
                    dy = 0

                current_idx = self.image_view_ref.currentIndex
                if dy > 0:
                    new_idx = max(0, current_idx - 1)
                else:
                    new_idx = min(num_slices - 1, current_idx + 1)
                
                self.image_view_ref.setCurrentIndex(new_idx)
                ev.accept()
                return
        
        ev.accept()


class DICOMImageView(pg.ImageView):
    """Custom ImageView that tracks active hover pane."""
    def __init__(self, panel_name, main_window_ref, *args, **kwargs):
        self.panel_name = panel_name
        self.main_window_ref = main_window_ref
        self.custom_view = DICOMViewBox(self)
        super().__init__(*args, view=self.custom_view, **kwargs)

    def enterEvent(self, event):
        """Tracks which viewer panel the mouse is currently hovering over."""
        self.main_window_ref.active_viewer = self
        super().enterEvent(event)



class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Medical Imaging Application")
        
        # Project state tracking
        self.is_project_loaded = False
        self.current_project_name = None
        self.current_project_path = None
        
        self._init_menu_bar()
        self.menuBar().setStyleSheet("""
            QMenuBar {
                background-color: #121212;
                color: #ffffff;
                font-weight: bold;
                border-bottom: 1px solid #2d2d2d;
            }
            QMenuBar::item {
                background-color: transparent;
                padding: 6px 12px;
                color: #e0e0e0;
            }
            QMenuBar::item:selected {
                background-color: #2c3e50;
                border-radius: 4px;
            }
            QMenu {
                background-color: #1e1e1e;
                color: #e0e0e0;
                border: 1px solid #2d2d2d;
            }
            QMenu::item {
                background-color: transparent;
                padding: 6px 20px;
            }
            QMenu::item:selected {
                background-color: #3498db;
                color: #ffffff;
            }
        """)
        self._init_ui()

    def _init_menu_bar(self):
        """Creates the top application menu bar."""
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu("&File")
        
        # New Project Action
        new_project_action = QAction("&New Project", self)
        new_project_action.setShortcut(QKeySequence.New)
        new_project_action.triggered.connect(self._on_new_project)
        
        # Load Project Action
        load_project_action = QAction("&Load Project...", self)
        load_project_action.setShortcut(QKeySequence.Open)
        load_project_action.triggered.connect(self._on_load_project)
        
        # Close Project Action
        close_project_action = QAction("&Close Project", self)
        close_project_action.triggered.connect(self._on_close_project)
        
        # Exit Action
        exit_action = QAction("E&xit", self)
        exit_action.setShortcut(QKeySequence.Quit)
        exit_action.triggered.connect(self.close)
        
        # Populate File menu hierarchy
        file_menu.addAction(new_project_action)
        file_menu.addAction(load_project_action)
        file_menu.addAction(close_project_action)
        file_menu.addSeparator()
        file_menu.addAction(exit_action)

        # --- Data Menu ---
        data_menu = menu_bar.addMenu("&Data")
        
        add_images_action = QAction("&Add Images...", self)
        add_images_action.triggered.connect(self._on_add_images)
        
        delete_images_action = QAction("&Delete Images...", self)
        delete_images_action.triggered.connect(self._on_delete_images)
        
        data_menu.addAction(add_images_action)
        data_menu.addAction(delete_images_action)


        # --- Analyse Menu ---
        analyse_menu = menu_bar.addMenu("&Analyse")
        
        metadata_correlate_action = QAction("&Meta-data Correlate", self)
        metadata_correlate_action.triggered.connect(self._on_metadata_correlate)
        
        pairwise_comparison_action = QAction("&Pair-wise Comparison", self)
        pairwise_comparison_action.triggered.connect(self._on_pairwise_comparison)
        
        likert_rating_action = QAction("&Likert Rating", self)
        likert_rating_action.triggered.connect(self._on_likert_rating)
        
        analyse_menu.addAction(metadata_correlate_action)
        analyse_menu.addAction(pairwise_comparison_action)
        analyse_menu.addAction(likert_rating_action)

    def _init_ui(self):
        """Sets up the empty central workspace placeholder."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(0, 0, 0, 0)
        
        self.placeholder_label = QLabel(
            "Main Application Workspace Ready\n\n"
            "Use File -> New Project or Load Project to begin."
        )
        self.placeholder_label.setAlignment(Qt.AlignCenter)
        self.placeholder_label.setStyleSheet(
            "background-color: #121212; "
            "color: #e0e0e0; "
            "font-size: 18px; "
            "font-family: monospace;"
        )
        
        layout.addWidget(self.placeholder_label)

    def _on_new_project(self):
        """Checks/creates the data directory, prompts for a project name, and initializes structured JSON project files."""
        # 1. Prompt user for project name via a pop-up dialog
        project_name, ok = QInputDialog.getText(
            self, "New Project", "Enter project name:"
        )
        
        if not ok or not project_name.strip():
            return
            
        project_name = project_name.strip()
        
        # 2. Check if 'data' directory exists in current working directory and create if missing
        data_dir = Path("data")
        try:
            data_dir.mkdir(exist_ok=True)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not create 'data' directory:\n{str(e)}")
            return

        # 3. Create project sub-directory inside 'data'
        project_dir = data_dir / project_name
        if project_dir.exists():
            QMessageBox.warning(
                self, "Project Exists", 
                f"A project named '{project_name}' already exists in the data directory."
            )
            return

        try:
            project_dir.mkdir(parents=True, exist_ok=False)
            
            # 4. Create structured JSON metadata inside the .dat file
            creation_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            dat_file_path = project_dir / f"{project_name}.dat"
            
            project_metadata = {
                "project_name": project_name,
                "creation_date": creation_date,
                "parameters_tracked": [],
                "activity_log": [
                    {
                        "timestamp": creation_date,
                        "action": "PROJECT_CREATED",
                        "file": "N/A"
                    }
                ]
            }
            
            with open(dat_file_path, "w", encoding="utf-8") as f:
                json.dump(project_metadata, f, indent=4)
            
            # Update instance state variables
            self.current_project_name = project_name
            self.current_project_path = project_dir
            self.is_project_loaded = True
            
            self.setWindowTitle(f"Medical Imaging Application - [Active Project: {project_name}]")
            self.placeholder_label.setText(
                f"Active Project: {project_name}\n"
                f"Directory: {self.current_project_path.resolve()}\n"
                f"Created: {creation_date}"
            )
            
            QMessageBox.information(
                self, "Project Created", 
                f"Successfully created project '{project_name}'!"
            )
            print(f'Successfully created {project_name}')
            
        except Exception as e:
            QMessageBox.critical(
                self, "Error", 
                f"Failed to initialize project files:\n{str(e)}"
            )

    def _on_load_project(self):
        """Scans the data directory, presents a project selection window, and loads the chosen project."""
        data_dir = Path("data")
        if not data_dir.exists() or not data_dir.is_dir():
            QMessageBox.warning(self, "No Projects Found", "The 'data' directory does not exist.")
            return

        # Gather all subdirectories inside data/
        project_folders = [p.name for p in data_dir.iterdir() if p.is_dir()]
        if not project_folders:
            QMessageBox.warning(self, "No Projects Found", "No project folders found in the 'data' directory.")
            return

        # Prompt user to choose a project from the list
        selected_project, ok = QInputDialog.getItem(
            self, "Load Project", "Select a project to load:", project_folders, 0, False
        )

        if not ok or not selected_project:
            return

        project_path = data_dir / selected_project
        dat_file_path = project_path / f"{selected_project}.dat"

        if not dat_file_path.exists():
            QMessageBox.warning(self, "Invalid Project", f"Project metadata file missing for '{selected_project}'.")
            return

        try:
            # Read JSON metadata file
            with open(dat_file_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            
            creation_date = metadata.get("creation_date", "Unknown")

            # Update instance state variables & flags
            self.current_project_name = selected_project
            self.current_project_path = project_path
            self.is_project_loaded = True

            # Update UI workspace
            self.setWindowTitle(f"Medical Imaging Application - [Active Project: {selected_project}]")
            self.placeholder_label.setText(
                f"Active Project: {selected_project}\n"
                f"Directory: {self.current_project_path.resolve()}\n"
                f"Created: {creation_date} (Loaded)"
            )

            # Optional: Log the load action
            self.log_project_action("PROJECT_LOADED")

            QMessageBox.information(
                self, "Project Loaded", 
                f"Successfully loaded project '{selected_project}'!"
            )
            print(f"Successfully loaded project '{selected_project}'")

        except Exception as e:
            QMessageBox.critical(
                self, "Error", 
                f"Failed to load project metadata:\n{str(e)}"
            )

    def _on_close_project(self):
        """Placeholder handler for closing the active project workspace."""
        pass

    def log_project_action(self, action_type, filename="N/A"):
        """Appends an activity log entry to the active project's JSON metadata file."""
        if not self.is_project_loaded or not self.current_project_path:
            return
            
        dat_file_path = self.current_project_path / f"{self.current_project_name}.dat"
        
        if not dat_file_path.exists():
            return

        try:
            # Read existing JSON data
            with open(dat_file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                
            # Create new log entry
            new_log = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "action": action_type,  # e.g., "IMAGE_LOADED", "IMAGE_SAVED"
                "file": filename
            }
            
            # Append and write back
            data.setdefault("activity_log", []).append(new_log)
            
            with open(dat_file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
                
        except Exception as e:
            print(f"Failed to write project action log: {str(e)}")

    def _on_add_images(self):  #refactored
        """Allows selecting DICOM files, safely anonymizes PHI tags via pydicom,
        saves all files into an auto-incrementing 'Image set X' folder, and logs the action."""
        if not self.is_project_loaded or not self.current_project_path:
            QMessageBox.warning(self, "No Project", "Please create or load a project first.")
            return

        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select DICOM Files",
            "",
            "DICOM Files (*.dcm *.dicom);;All Files (*)",
        )
        if not file_paths:
            return

        try:
            project_path = Path(self.current_project_path)
            set_idx, image_set_dir = next_image_set_dir(project_path)
            saved_count = anonymize_and_save_dicom_files(file_paths, image_set_dir, set_idx)

            folder_name = image_set_dir.name
            self.log_project_action("IMAGES_ADDED", f"{folder_name} ({saved_count} files)")

            QMessageBox.information(
                self,
                "Images Added",
                f"Successfully anonymized and saved {saved_count} file(s) into '{folder_name}'!",
            )
            print(f"Successfully added {saved_count} images to {folder_name}")

        except Exception as e:
            QMessageBox.critical(
                self,
                "Error",
                f"Failed to process and save DICOM images:\n{str(e)}",
            )

    def _on_delete_images(self):  #refactored
        """Prompts user to select an 'Image set X' folder and deletes it entirely from the active project."""
        if not self.is_project_loaded or not self.current_project_path:
            QMessageBox.warning(self, "No Project", "Please create or load a project first.")
            return

        project_path = Path(self.current_project_path)
        image_sets = list_image_set_names(project_path)

        if not image_sets:
            QMessageBox.warning(self, "No Image Sets", "No image set folders found in the active project.")
            return

        selected_set, ok = QInputDialog.getItem(
            self, "Delete Images", "Select image set folder to delete:", image_sets, 0, False
        )
        if not ok or not selected_set:
            return

        confirm = QMessageBox.question(
            self,
            "Confirm Deletion",
            f"Are you sure you want to permanently delete '{selected_set}' and all its files?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return

        try:
            delete_image_set_dir(project_path, selected_set)
            self.log_project_action("IMAGES_DELETED", selected_set)

            QMessageBox.information(
                self,
                "Images Deleted",
                f"Successfully deleted '{selected_set}'.",
            )
            print(f"Successfully deleted image set folder: {selected_set}")

        except Exception as e:
            QMessageBox.critical(
                self,
                "Error",
                f"Failed to delete image set folder:\n{str(e)}",
            )

    def _on_metadata_correlate(self):
        """Scans image sets, extracts DICOM metadata tags, pre-selects previously tracked tags, 
        presents a frequency-sorted checkbox dialog, and updates 'parameters_tracked' in the project .dat file."""
        if not self.is_project_loaded or not self.current_project_path:
            QMessageBox.warning(self, "No Project", "Please create or load a project first.")
            return

        # 1. Check if more than 1 image set is loaded in the project
        image_sets = [
            p for p in self.current_project_path.iterdir() 
            if p.is_dir() and p.name.startswith("Image set")
        ]
        
        if len(image_sets) <= 1:
            QMessageBox.warning(
                self, "Insufficient Data", 
                "Meta-data correlation requires more than 1 image set in the project."
            )
            return

        try:
            import pydicom
            from collections import defaultdict
            from PySide6.QtWidgets import QDialog, QScrollArea, QDialogButtonBox

            # 2. Load already tracked parameters from the project .dat file
            dat_file_path = self.current_project_path / f"{self.current_project_name}.dat"
            existing_tracked = []
            if dat_file_path.exists():
                with open(dat_file_path, "r", encoding="utf-8") as f:
                    project_data = json.load(f)
                    existing_tracked = project_data.get("parameters_tracked", [])

            tag_counts = defaultdict(int)
            total_datasets = 0

            # 3. Iterate through every image set and extract metadata tags
            for img_set in image_sets:
                for file_path in img_set.iterdir():
                    if file_path.is_file():
                        try:
                            # stop_before_pixels=True makes header scanning fast
                            ds = pydicom.dcmread(file_path, stop_before_pixels=True)
                            total_datasets += 1
                            
                            # Count occurrences of valid tag keywords
                            for elem in ds:
                                if elem.keyword:
                                    tag_counts[elem.keyword] += 1
                        except Exception:
                            pass  # Skip non-DICOM or unreadable files

            if not tag_counts:
                QMessageBox.warning(self, "No Metadata Found", "No valid DICOM tags found in the image sets.")
                return

            # Sort tags by frequency (highest count first)
            sorted_tags = sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)

            # 4. Create a popup dialog window with checkboxes
            dialog = QDialog(self)
            dialog.setWindowTitle("Meta-data Correlate - Select Parameters")
            dialog.resize(450, 550)

            dialog_layout = QVBoxLayout(dialog)
            
            info_label = QLabel(
                f"Scanned {total_datasets} datasets across {len(image_sets)} image sets.\n"
                "Select parameters to track for correlation:"
            )
            dialog_layout.addWidget(info_label)

            # Scroll area for long list of metadata tags
            scroll_area = QScrollArea()
            scroll_area.setWidgetResizable(True)
            scroll_content = QWidget()
            scroll_layout = QVBoxLayout(scroll_content)

            checkboxes = {}
            for tag_name, count in sorted_tags:
                cb = QCheckBox(f"{tag_name} ({count} datasets)")
                
                # Pre-select if it was already saved as tracked
                if tag_name in existing_tracked:
                    cb.setChecked(True)
                    
                scroll_layout.addWidget(cb)
                checkboxes[tag_name] = cb

            scroll_content.setLayout(scroll_layout)
            scroll_area.setWidget(scroll_content)
            dialog_layout.addWidget(scroll_area)

            # Dialog action buttons (Confirm/Cancel)
            buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            dialog_layout.addWidget(buttons)

            if dialog.exec() != QDialog.Accepted:
                return

            # 5. Gather selected metadata tags
            selected_tags = [tag for tag, cb in checkboxes.items() if cb.isChecked()]

            # 6. Save selected parameters back into parameters_tracked key in the project .dat file
            with open(dat_file_path, "r", encoding="utf-8") as f:
                project_data = json.load(f)
            
            project_data["parameters_tracked"] = selected_tags
            
            with open(dat_file_path, "w", encoding="utf-8") as f:
                json.dump(project_data, f, indent=4)

            # 7. Log the action
            self.log_project_action("PARAMETERS_TRACKED_UPDATED", f"{len(selected_tags)} parameters selected")

            QMessageBox.information(
                self, "Parameters Saved",
                f"Successfully saved {len(selected_tags)} tracked parameter(s) to project metadata!"
            )
            print(f"Updated tracked parameters: {selected_tags}")

        except Exception as e:
            QMessageBox.critical(
                self, "Error",
                f"Failed during meta-data correlation process:\n{str(e)}"
            )

    def _on_likert_rating(self):
        """Initializes the Likert rating workflow, presenting randomized image sets, 
        interactive DICOM viewing, and scale rating controls in the main window."""
        if not self.is_project_loaded or not self.current_project_path:
            QMessageBox.warning(self, "No Project", "Please create or load a project first.")
            return

        # 1. Check for existing image sets
        image_sets = [
            p.name for p in self.current_project_path.iterdir() 
            if p.is_dir() and p.name.startswith("Image set")
        ]
        
        if not image_sets:
            QMessageBox.warning(self, "No Image Sets", "No image set folders found in the active project to rate.")
            return

        # 2. Popup dialog for Evaluator Name and Likert Scale Range
        dialog = QDialog(self)
        dialog.setWindowTitle("Likert Rating Setup")
        dialog.resize(350, 200)
        form_layout = QVBoxLayout(dialog)

        form_layout.addWidget(QLabel("Enter Evaluator Name:"))
        evaluator_input = QLineEdit()
        form_layout.addWidget(evaluator_input)

        form_layout.addWidget(QLabel("Select Likert Scale Range (e.g., 5 for 1-5):"))
        scale_spin = QSpinBox()
        scale_spin.setRange(2, 10)
        scale_spin.setValue(5)
        form_layout.addWidget(scale_spin)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form_layout.addWidget(buttons)

        if dialog.exec() != QDialog.Accepted:
            return

        evaluator_name = evaluator_input.text().strip()
        if not evaluator_name:
            QMessageBox.warning(self, "Invalid Input", "Evaluator name cannot be empty.")
            return

        scale_max = scale_spin.value()

        # 3. Randomize image set order
        import random
        random.shuffle(image_sets)

        # Initialize workflow state variables
        self.likert_evaluator = evaluator_name
        self.likert_scale_max = scale_max
        self.likert_image_sets = image_sets
        self.likert_current_index = 0
        self.likert_ratings = {}  # Maps image_set_name -> rating integer

        # 4. Build the Likert Rating UI inside the Single Main Window
        self._build_likert_ui()
        self._load_current_likert_image_set()

    def _build_likert_ui(self):
        """Constructs the single-window layout for Likert rating with custom styling 
        and controls constrained to the central ~80% width."""
        from PySide6.QtWidgets import (
            QWidget, QVBoxLayout, QHBoxLayout, QRadioButton, 
            QButtonGroup, QPushButton, QProgressBar, QLabel, QFrame
        )
        from PySide6.QtCore import Qt

        # -------------------------------------------------------------
        # 1. Menu Bar Styling
        # -------------------------------------------------------------
        # Adjust colors (#2c3e50, #34495e, white) to match your application theme
        self.menuBar().setStyleSheet("""
            QMenuBar {
                background-color: #2c3e50;
                color: #ffffff;
                font-weight: bold;
            }
            QMenuBar::item {
                background-color: transparent;
                padding: 6px 12px;
            }
            QMenuBar::item:selected {
                background-color: #34495e;
                border-radius: 4px;
            }
            QMenu {
                background-color: #ffffff;
                color: #333333;
                border: 1px solid #cccccc;
            }
            QMenu::item:selected {
                background-color: #e8f4f8;
                color: #000000;
            }
        """)

        # -------------------------------------------------------------
        # 2. Main Layout Setup
        # -------------------------------------------------------------
        central_widget = QWidget(self)
        central_widget.setStyleSheet("background-color: #121212;")
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)

        # Header Info Label
        self.likert_info_label = QLabel()
        self.likert_info_label.setStyleSheet("color: #e0e0e0; font-weight: bold; font-size: 14px; margin-bottom: 4px;")
        main_layout.addWidget(self.likert_info_label)

        # DICOM Image Viewer Setup (takes up maximum available space)
        self.active_viewer = None
        self.likert_image_view = DICOMImageView("likert_panel", self)
        main_layout.addWidget(self.likert_image_view, stretch=1)

        # -------------------------------------------------------------
        # 3. Central 80% Width Container for Controls
        # -------------------------------------------------------------
        controls_container = QWidget()
        controls_outer_layout = QHBoxLayout(controls_container)
        controls_outer_layout.setContentsMargins(0, 0, 0, 0)

        # Left spacer (10% width)
        controls_outer_layout.addStretch(1)

        # Center content box (80% width)
        center_box = QFrame()
        center_box.setObjectName("LikertRatingPanel")
        
        # Style for the Likert Rating Bar background
        center_box.setStyleSheet("""
            QFrame#LikertRatingPanel {
                background-color: #121212;
                border: 1px solid #2d2d2d;
                border-radius: 8px;
                padding: 10px;
            }
            QLabel {
                color: #e0e0e0;
            }
            QRadioButton {
                color: #e0e0e0;
                font-size: 13px;
                font-weight: bold;
                padding: 4px;
            }
            QRadioButton::indicator {
                width: 14px;
                height: 14px;
                border: 1px solid #555555;
                background: #1e1e1e;
                border-radius: 7px;
            }
            QRadioButton::indicator:checked {
                background: #3498db;
                border: 1px solid #3498db;
            }
            QPushButton {
                background-color: #2c3e50;
                color: #ffffff;
                border: 1px solid #3d4f61;
                border-radius: 4px;
                padding: 8px 16px;
                font-weight: bold;
                min-width: 90px;
            }
            QPushButton:hover {
                background-color: #34495e;
            }
            QPushButton:disabled {
                background-color: #1e1e1e;
                color: #666666;
                border: 1px solid #2d2d2d;
            }
            QProgressBar {
                background-color: #1e1e1e;
                border: 1px solid #2d2d2d;
                border-radius: 4px;
                text-align: center;
                color: #e0e0e0;
                height: 18px;
            }
            QProgressBar::chunk {
                background-color: #3498db;
                border-radius: 3px;
            }
        """)


        center_layout = QVBoxLayout(center_box)
        center_layout.setSpacing(10)

        # Likert Scale Radio Buttons
        scale_widget = QWidget()
        scale_layout = QHBoxLayout(scale_widget)
        scale_layout.setContentsMargins(0, 0, 0, 0)
        scale_layout.setAlignment(Qt.AlignCenter)

        scale_label = QLabel("Rating:")
        scale_label.setStyleSheet("font-weight: bold; font-size: 13px; margin-right: 10px;")
        scale_layout.addWidget(scale_label)

        self.likert_button_group = QButtonGroup(self)
        self.likert_radio_buttons = []
        for i in range(1, self.likert_scale_max + 1):
            rb = QRadioButton(str(i))
            scale_layout.addWidget(rb)
            self.likert_button_group.addButton(rb, i)
            self.likert_radio_buttons.append(rb)

        center_layout.addWidget(scale_widget)

        # Progress Bar
        self.likert_progress_bar = QProgressBar()
        self.likert_progress_bar.setRange(0, len(self.likert_image_sets))
        center_layout.addWidget(self.likert_progress_bar)

        # Navigation Buttons
        nav_layout = QHBoxLayout()
        nav_layout.setAlignment(Qt.AlignCenter)

        self.likert_prev_btn = QPushButton("Previous")
        self.likert_prev_btn.clicked.connect(self._on_likert_prev)

        self.likert_next_btn = QPushButton("Next")
        self.likert_next_btn.clicked.connect(self._on_likert_next)

        nav_layout.addWidget(self.likert_prev_btn)
        nav_layout.addSpacing(20)
        nav_layout.addWidget(self.likert_next_btn)

        center_layout.addLayout(nav_layout)

        # Add central 80% box to outer layout with stretch ratio 8
        controls_outer_layout.addWidget(center_box, stretch=8)

        # Right spacer (10% width)
        controls_outer_layout.addStretch(1)

        main_layout.addWidget(controls_container)

        self.setCentralWidget(central_widget)

    def _load_current_likert_image_set(self):
        """Loads DICOM slices via dicom_io, displays in PyQtGraph, and syncs Likert UI state."""
        current_set_name = self.likert_image_sets[self.likert_current_index]
        set_dir = self.current_project_path / current_set_name
        if not set_dir.is_dir():
            return

        volume, window_center, window_width = load_dicom_volume(set_dir)
        if volume is not None:
            # (Frames, Rows, Columns) -> (Frames, Columns, Rows) for pyqtgraph
            pg_volume = np.transpose(volume, (0, 2, 1))
            self.likert_image_view.setImage(pg_volume)

            if window_center is not None and window_width is not None:
                half_w = window_width / 2.0
                self.likert_image_view.setLevels(window_center - half_w, window_center + half_w)

        # Update info & progress
        total = len(self.likert_image_sets)
        self.likert_info_label.setText(
            f"Evaluator: {self.likert_evaluator} | "
            f"Image Set {self.likert_current_index + 1} of {total} ({current_set_name})"
        )
        self.likert_progress_bar.setValue(self.likert_current_index)

        # Restore previous rating if already given
        self.likert_button_group.setExclusive(False)
        for rb in self.likert_radio_buttons:
            rb.setChecked(False)
        self.likert_button_group.setExclusive(True)

        if current_set_name in self.likert_ratings:
            saved_val = self.likert_ratings[current_set_name]
            for rb in self.likert_radio_buttons:
                if int(rb.text()) == saved_val:
                    rb.setChecked(True)

        # Button states
        self.likert_prev_btn.setEnabled(self.likert_current_index > 0)
        self.likert_next_btn.setText(
            "Finish & Save" if self.likert_current_index == total - 1 else "Next"
        )  #refactored

    def _capture_current_likert_rating(self):
        """Captures the selected radio button rating for the current image set."""
        checked_btn = self.likert_button_group.checkedButton()
        current_set_name = self.likert_image_sets[self.likert_current_index]
        if checked_btn:
            self.likert_ratings[current_set_name] = int(checked_btn.text())
        else:
            # Default to None or 0 if unrated
            if current_set_name not in self.likert_ratings:
                self.likert_ratings[current_set_name] = None

    def _on_likert_next(self):
        """Advances to the next image set or finishes and saves results if at the end."""
        self._capture_current_likert_rating()
        
        # Ensure rating is selected before moving forward
        current_set_name = self.likert_image_sets[self.likert_current_index]
        if self.likert_ratings.get(current_set_name) is None:
            QMessageBox.warning(self, "Rating Required", "Please select a Likert rating before proceeding.")
            return

        if self.likert_current_index < len(self.likert_image_sets) - 1:
            self.likert_current_index += 1
            self._load_current_likert_image_set()
        else:
            # Final set reached -> Save and close workflow
            self._save_likert_results()

    def _on_likert_prev(self):
        """Goes back to the previous image set."""
        self._capture_current_likert_rating()
        if self.likert_current_index > 0:
            self.likert_current_index -= 1
            self._load_current_likert_image_set()

    def _save_likert_results(self):
        """Compiles ratings and metadata into a CSV file inside the project's 'results' folder."""
        import csv
        import pydicom

        try:
            # Load tracked parameters from .dat file
            dat_file_path = self.current_project_path / f"{self.current_project_name}.dat"
            tracked_tags = []
            if dat_file_path.exists():
                with open(dat_file_path, "r", encoding="utf-8") as f:
                    project_data = json.load(f)
                    tracked_tags = project_data.get("parameters_tracked", [])

            # Create results directory
            results_dir = self.current_project_path / "results"
            results_dir.mkdir(parents=True, exist_ok=True)

            csv_filename = results_dir / f"Likert_{self.likert_evaluator}.csv"

            # Prepare CSV header: ImageSet, Rating, followed by each tracked metadata tag
            header = ["ImageSet", "Rating"] + tracked_tags

            rows = []
            for img_set_name in self.likert_image_sets:
                rating = self.likert_ratings.get(img_set_name, "NA")
                set_dir = self.current_project_path / img_set_name
                
                # Grab metadata from the first valid DICOM file in the set
                meta_values = {tag: "NA" for tag in tracked_tags}
                dcm_files = [f for f in set_dir.iterdir() if f.is_file()]
                if dcm_files:
                    try:
                        ds = pydicom.dcmread(dcm_files[0], stop_before_pixels=True)
                        for tag in tracked_tags:
                            if hasattr(ds, tag):
                                val = getattr(ds, tag)
                                meta_values[tag] = str(val) if val is not None else "NA"
                    except Exception:
                        pass

                row = [img_set_name, rating] + [meta_values[tag] for tag in tracked_tags]
                rows.append(row)

            # Write to CSV
            with open(csv_filename, mode="w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(header)
                writer.writerows(rows)

            self.log_project_action("LIKERT_RATING_COMPLETED", f"Evaluator: {self.likert_evaluator}")

            QMessageBox.information(
                self, "Evaluation Complete",
                f"Successfully saved results to:\n{csv_filename.resolve()}"
            )
            print(f"Likert results saved to {csv_filename}")

            # Reset back to default application shell state or placeholder view
            self._reset_main_window_view()

        except Exception as e:
            QMessageBox.critical(
                self, "Error",
                f"Failed to save Likert results:\n{str(e)}"
            )
    
    def _on_pairwise_comparison(self):
        """Initializes the Pair-wise Comparison workflow with robust path handling."""
        from pathlib import Path
        from PySide6.QtWidgets import QDialog, QVBoxLayout, QLabel, QLineEdit, QDialogButtonBox, QMessageBox

        if not self.is_project_loaded or not self.current_project_path:
            QMessageBox.warning(self, "No Project", "Please create or load a project first.")
            return

        # Ensure project path is a pathlib.Path object
        self.current_project_path = Path(self.current_project_path)

        # 1. Gather image sets
        image_sets = sorted([
            p.name for p in self.current_project_path.iterdir() 
            if p.is_dir() and p.name.startswith("Image set")
        ])
        
        n_items = len(image_sets)
        if n_items < 2:
            QMessageBox.warning(self, "Insufficient Data", "Pair-wise comparison requires at least 2 image sets.")
            return

        est_min_comparisons = n_items * 6
        est_max_comparisons = n_items * 12

        # 2. Popup dialog for Evaluator Name
        dialog = QDialog(self)
        dialog.setWindowTitle("Pair-wise Comparison Setup")
        dialog.resize(400, 220)
        form_layout = QVBoxLayout(dialog)

        form_layout.addWidget(QLabel("Enter Evaluator Name:"))
        evaluator_input = QLineEdit()
        form_layout.addWidget(evaluator_input)

        info_text = (
            f"Loaded Image Sets: {n_items}\n"
            f"Expected Comparisons: ~{est_min_comparisons} to {est_max_comparisons}\n"
            "Evaluations adaptively converge using the Bradley-Terry model."
        )
        info_label = QLabel(info_text)
        info_label.setStyleSheet("color: #a0a0a0; font-size: 12px; margin: 8px 0;")
        form_layout.addWidget(info_label)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form_layout.addWidget(buttons)

        if dialog.exec() != QDialog.Accepted:
            return

        evaluator_name = evaluator_input.text().strip()
        if not evaluator_name:
            QMessageBox.warning(self, "Invalid Input", "Evaluator name cannot be empty.")
            return

        self.pairwise_evaluator = evaluator_name
        self.pairwise_items = image_sets

        # 3. Define file paths explicitly
        results_dir = self.current_project_path / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        
        self.pairwise_state_file = self.current_project_path / f"bt_sorting_state_{evaluator_name}.csv"
        self.pairwise_result_file = results_dir / f"Pairwise_{evaluator_name}.csv"

        print(f"[Debug] State file path: {self.pairwise_state_file.resolve()}")

        # 4. Check for existing state/results and ask to resume
        if self.pairwise_state_file.exists():
            reply = QMessageBox.question(
                self, "Resume Session",
                f"Found previous evaluation state for '{evaluator_name}'.\nDo you want to continue from where you left off?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes
            )
            if reply == QMessageBox.No:
                self.pairwise_state_file.unlink()

        # 5. Initialize Bradley-Terry matrices and UI
        self._init_bradley_terry_state()
        self._build_pairwise_ui()
        self._load_next_pairwise_pair()

    def _init_bradley_terry_state(self):  #refactored
        """Initializes or loads Bradley-Terry win/match matrices, comparison count, and stability state."""
        self.item_to_idx = {item: i for i, item in enumerate(self.pairwise_items)}

        try:
            (
                self.bt_wins,
                self.bt_matches,
                self.bt_comparisons,
                self.bt_stable_streak,
                self.bt_previous_ranking,
            ) = load_bt_state_csv(self.pairwise_state_file, self.pairwise_items)
        except Exception as e:
            print(f"Error loading state: {e}")
            n = len(self.pairwise_items)
            self.bt_wins = [[0.1] * n for _ in range(n)]
            self.bt_matches = [[0.2] * n for _ in range(n)]
            for i in range(n):
                self.bt_wins[i][i] = 0.0
                self.bt_matches[i][i] = 0.0
            self.bt_comparisons = 0
            self.bt_stable_streak = 0
            self.bt_previous_ranking = list(self.pairwise_items)

        self.bt_p = compute_bt_scores(self.bt_wins, self.bt_matches)

    def _build_pairwise_ui(self):
        """Constructs the side-by-side DICOM viewing window layout with bottom choice panel and keyboard shortcuts."""
        from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFrame
        from PySide6.QtGui import QKeySequence, QShortcut
        from PySide6.QtCore import Qt

        central_widget = QWidget(self)
        central_widget.setStyleSheet("background-color: #121212;")
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)

        # Header Info Label
        self.pairwise_info_label = QLabel()
        self.pairwise_info_label.setStyleSheet("color: #e0e0e0; font-weight: bold; font-size: 14px;")
        main_layout.addWidget(self.pairwise_info_label)

        # Side-by-Side Viewers Layout
        viewers_layout = QHBoxLayout()
        
        # Left Viewer Panel
        left_panel = QVBoxLayout()
        self.pairwise_label1 = QLabel("Image A")
        self.pairwise_label1.setStyleSheet("color: #3498db; font-weight: bold; font-size: 13px;")
        left_panel.addWidget(self.pairwise_label1)
        
        self.viewer1 = DICOMImageView("pairwise_left", self)
        left_panel.addWidget(self.viewer1, stretch=1)
        viewers_layout.addLayout(left_panel)

        # Right Viewer Panel
        right_panel = QVBoxLayout()
        self.pairwise_label2 = QLabel("Image B")
        self.pairwise_label2.setStyleSheet("color: #e74c3c; font-weight: bold; font-size: 13px;")
        right_panel.addWidget(self.pairwise_label2)
        
        self.viewer2 = DICOMImageView("pairwise_right", self)
        right_panel.addWidget(self.viewer2, stretch=1)
        viewers_layout.addLayout(right_panel)

        main_layout.addLayout(viewers_layout, stretch=4)

        # Bottom Choice & Control Panel
        control_frame = QFrame()
        control_frame.setStyleSheet("""
            QFrame {
                background-color: #1e1e1e;
                border: 1px solid #2d2d2d;
                border-radius: 8px;
                padding: 10px;
            }
            QPushButton {
                background-color: #2c3e50;
                color: #ffffff;
                border: 1px solid #3d4f61;
                border-radius: 4px;
                padding: 10px 20px;
                font-weight: bold;
                font-size: 13px;
                min-width: 140px;
            }
            QPushButton:hover {
                background-color: #34495e;
            }
            QPushButton#saveExitBtn {
                background-color: #c0392b;
                border: 1px solid #e74c3c;
            }
            QPushButton#saveExitBtn:hover {
                background-color: #e74c3c;
            }
        """)
        control_layout = QHBoxLayout(control_frame)
        control_layout.setAlignment(Qt.AlignCenter)

        self.btn_choice1 = QPushButton("[1] Image A is Better")
        self.btn_choice1.clicked.connect(lambda: self._handle_pairwise_choice(True))
        
        self.btn_choice2 = QPushButton("[2] Image B is Better")
        self.btn_choice2.clicked.connect(lambda: self._handle_pairwise_choice(False))

        self.btn_save_exit = QPushButton("Save & Exit ([q])")
        self.btn_save_exit.setObjectName("saveExitBtn")
        self.btn_save_exit.clicked.connect(self._save_and_exit_pairwise)

        control_layout.addWidget(self.btn_choice1)
        control_layout.addSpacing(15)
        control_layout.addWidget(self.btn_choice2)
        control_layout.addSpacing(30)
        control_layout.addWidget(self.btn_save_exit)

        main_layout.addWidget(control_frame)
        self.setCentralWidget(central_widget)

        # ==========================================
        # KEYBOARD SHORTCUT BINDINGS
        # ==========================================
        self.shortcut_1 = QShortcut(QKeySequence("1"), self)
        self.shortcut_1.activated.connect(lambda: self._handle_pairwise_choice(True))

        self.shortcut_2 = QShortcut(QKeySequence("2"), self)
        self.shortcut_2.activated.connect(lambda: self._handle_pairwise_choice(False))

        self.shortcut_q = QShortcut(QKeySequence("q"), self)
        self.shortcut_q.activated.connect(self._save_and_exit_pairwise)

    def _load_next_pairwise_pair(self):  #refactored
        """Picks the next pair using uncertainty-weighted priority pairing and loads them into viewers."""
        items = self.pairwise_items
        n = len(items)
        if n < 2:
            return

        match_counts = [sum(self.bt_matches[i]) for i in range(n)]
        pair = select_uncertainty_pair(
            items=items,
            scores=self.bt_p,
            match_counts=match_counts,
            window=2,
        )
        if pair is None:
            return

        item1, item2 = pair
        self.current_pair = (item1, item2)

        self._load_dicom_into_viewer(item1, self.viewer1)
        self._load_dicom_into_viewer(item2, self.viewer2)

        self.pairwise_label1.setText(f"[1] {item1}")
        self.pairwise_label2.setText(f"[2] {item2}")
        self.pairwise_info_label.setText(
            f"Evaluator: {self.pairwise_evaluator} | Comparisons: {self.bt_comparisons}"
        ) #refactored

    def _load_dicom_into_viewer(self, set_name, viewer):  #refactored
        """Helper to load and render DICOM volume slices with Hounsfield Units & W/L."""
        set_dir = self.current_project_path / set_name
        if not set_dir.is_dir():
            return

        volume, window_center, window_width = load_dicom_volume(set_dir)
        if volume is None:
            return

        pg_volume = np.transpose(volume, (0, 2, 1))  # Orient for pyqtgraph
        viewer.setImage(pg_volume)
        if window_center is not None and window_width is not None:
            half_w = window_width / 2.0
            viewer.setLevels(window_center - half_w, window_center + half_w)

    def _handle_pairwise_choice(self, item1_wins):  #refactored
        """Processes the user's comparison choice, updates Bradley-Terry matrix, saves state, and checks convergence."""
        item1, item2 = self.current_pair
        idx1 = self.item_to_idx[item1]
        idx2 = self.item_to_idx[item2]

        self.bt_comparisons += 1
        self.bt_matches, self.bt_wins = record_pairwise_outcome(
            self.bt_matches, self.bt_wins, idx1, idx2, item1_wins
        )

        self.bt_p = compute_bt_scores(self.bt_wins, self.bt_matches)
        self._save_pairwise_state()

        n = len(self.pairwise_items)
        if not getattr(self, "bt_previous_ranking", None):
            self.bt_previous_ranking = []

        if self.bt_comparisons % 5 == 0:
            should_stop, reason, new_streak, current_ranking, _rho = evaluate_convergence(
                items=self.pairwise_items,
                scores=self.bt_p,
                matches=self.bt_matches,
                previous_ranking=self.bt_previous_ranking,
                comparisons=self.bt_comparisons,
                stable_streak=getattr(self, "bt_stable_streak", 0),
                min_matches_required=8,
                rho_threshold=0.88,
                streak_required=3,
                max_per_item=15,
            )
            self.bt_stable_streak = new_streak
            self.bt_previous_ranking = current_ranking

            if should_stop:
                QMessageBox.information(self, "Convergence Achieved", reason)
                self._finalize_pairwise_results()
                return

        self._load_next_pairwise_pair()

    def _save_pairwise_state(self):
        """Saves current sorting state, matrices, comparison count, and stability streak to CSV."""
        import csv
        try:
            with open(self.pairwise_state_file, mode='w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                # Save item list
                writer.writerow(["ITEMS"] + list(map(str, self.pairwise_items)))
                # Save progress metrics
                writer.writerow(["COMPARISONS", self.bt_comparisons])
                writer.writerow(["STABLE_STREAK", self.bt_stable_streak])
                writer.writerow(["PREVIOUS_RANKING"] + list(map(str, self.bt_previous_ranking)))
                # Save wins matrix
                writer.writerow(["WINS_MATRIX"])
                for row in self.bt_wins: 
                    writer.writerow(row)
                # Save matches matrix
                writer.writerow(["MATCHES_MATRIX"])
                for row in self.bt_matches: 
                    writer.writerow(row)
            print(f"[State Saved] Successfully wrote to {self.pairwise_state_file.resolve()}")
        except Exception as e:
            print(f"[Error] Failed to save state: {e}")

    def _save_and_exit_pairwise(self):
        """Saves current state and exits back to main dashboard."""
        self._save_pairwise_state()
        QMessageBox.information(self, "State Saved", "Progress successfully saved. You can resume anytime.")
        self._reset_main_window_view()

    def _finalize_pairwise_results(self):
        """Computes final Bradley-Terry rankings, appends tracked metadata, and saves to CSV in the results folder."""
        import csv
        import math
        import pydicom
        import json

        n = len(self.pairwise_items)
        final_ranking = [self.pairwise_items[i] for i in sorted(range(n), key=lambda x: self.bt_p[x], reverse=True)]

        try:
            # 1. Load tracked metadata parameters from .dat file
            dat_file_path = self.current_project_path / f"{self.current_project_name}.dat"
            tracked_tags = []
            if dat_file_path.exists():
                with open(dat_file_path, "r", encoding="utf-8") as f:
                    project_data = json.load(f)
                    tracked_tags = project_data.get("parameters_tracked", [])

            results_dir = self.current_project_path / "results"
            results_dir.mkdir(parents=True, exist_ok=True)

            # 2. Prepare CSV header with score metrics followed by tracked tags
            header = ["Rank", "ImageSet", "LogAbilityScore", "TotalMatches"] + tracked_tags

            rows = []
            for rank, item in enumerate(final_ranking, start=1):
                idx = self.item_to_idx[item]
                log_score = math.log(max(self.bt_p[idx], 1e-6))
                matches_played = int(sum(self.bt_matches[idx]))

                # 3. Grab metadata from the first valid DICOM file in the image set
                set_dir = self.current_project_path / item
                meta_values = {tag: "NA" for tag in tracked_tags}
                dcm_files = [f for f in set_dir.iterdir() if f.is_file()] if set_dir.exists() else []
                if dcm_files:
                    try:
                        ds = pydicom.dcmread(dcm_files[0], stop_before_pixels=True)
                        for tag in tracked_tags:
                            if hasattr(ds, tag):
                                val = getattr(ds, tag)
                                meta_values[tag] = str(val) if val is not None else "NA"
                    except Exception:
                        pass

                row = [rank, item, f"{log_score:.4f}", matches_played] + [meta_values[tag] for tag in tracked_tags]
                rows.append(row)

            # 4. Write out to the pairwise result CSV file
            with open(self.pairwise_result_file, mode='w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(rows)

            # Clean up active state file on successful completion
            if self.pairwise_state_file.exists():
                self.pairwise_state_file.unlink()

            QMessageBox.information(
                self, "Evaluation Complete",
                f"Pair-wise ranking saved successfully to:\n{self.pairwise_result_file.resolve()}"
            )
            self._reset_main_window_view()

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save results:\n{str(e)}")

    def _reset_main_window_view(self):
        """Restores the clean, centered active project dashboard view."""
        from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel
        from PySide6.QtCore import Qt

        central_widget = QWidget(self)
        central_widget.setStyleSheet("background-color: #121212;")
        layout = QVBoxLayout(central_widget)
        layout.setAlignment(Qt.AlignCenter)

        # Retrieve creation date from project metadata if possible
        creation_date = "Unknown"
        try:
            dat_file_path = self.current_project_path / f"{self.current_project_name}.dat"
            if dat_file_path.exists():
                with open(dat_file_path, "r", encoding="utf-8") as f:
                    metadata = json.load(f)
                    creation_date = metadata.get("creation_date", "Unknown")
        except Exception:
            pass

        # Create styled dashboard label with light text for dark mode
        self.placeholder_label = QLabel(
            f"Active Project: {self.current_project_name}\n\n"
            f"Directory: {self.current_project_path.resolve()}\n\n"
            f"Created: {creation_date}"
        )
        self.placeholder_label.setAlignment(Qt.AlignCenter)
        self.placeholder_label.setStyleSheet("font-size: 14px; color: #e0e0e0; line-height: 140%;")
        
        layout.addWidget(self.placeholder_label)
        self.setCentralWidget(central_widget)

        # Restore window title
        self.setWindowTitle(f"Medical Imaging Application - [Active Project: {self.current_project_name}]")