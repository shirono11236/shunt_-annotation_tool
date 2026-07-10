from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QColor, QImage, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .annotation_model import AnnotationStore, BeatAnnotation
from .audio_loader import AudioData, find_wavs, load_wav
from .config import GenerationConfig, load_config, save_config
from .exporter import export_all_annotations, export_file_annotations, write_annotations
from .peak_detector import detect_peaks
from .spectrogram import colorize_uint8, display_spectrogram_uint8, peak_spectrogram_uint8
from .utils import ensure_output_dirs


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        pg.setConfigOptions(imageAxisOrder="row-major")
        self.setWindowTitle("Shunt Spectrogram Annotator")
        self.resize(1400, 850)
        self.config = load_config()
        self.store = AnnotationStore()
        self.wav_files: list[Path] = []
        self.current_index = -1
        self.audio: AudioData | None = None
        self.selected_peak_index = -1
        self.output_dir = Path("output")
        ensure_output_dirs(self.output_dir)

        self.file_list = QListWidget()
        self.status_label = QLabel("No folder loaded")
        self.preview_label = QLabel("No peak selected")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumHeight(360)
        self.preview_label.setStyleSheet("background: #202124; color: #ddd;")
        self.wave_plot = pg.PlotWidget()
        self.wave_plot.setLabel("bottom", "Time", units="s")
        self.wave_plot.setLabel("left", "Amplitude")
        self.wave_plot.setMouseEnabled(x=False, y=False)
        self.wave_plot.setMenuEnabled(False)
        self.display_mode_combo = QComboBox()
        self.display_mode_combo.addItems(["spectrogram", "waveform"])
        self.display_mode_combo.currentTextChanged.connect(lambda _: self._plot_main_view())
        self.peak_lines: list[pg.InfiniteLine] = []
        self.region_items: list[pg.LinearRegionItem] = []

        self._build_ui()
        self._bind_shortcuts()
        self.wave_plot.scene().sigMouseClicked.connect(self._on_plot_clicked)

    def _build_ui(self) -> None:
        splitter = QSplitter()
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_center_panel())
        splitter.addWidget(self._build_right_panel())
        splitter.setSizes([280, 820, 300])
        self.setCentralWidget(splitter)

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        load_button = QPushButton("Open wav folder")
        prev_button = QPushButton("Previous")
        next_button = QPushButton("Next")
        load_button.clicked.connect(self.open_wav_folder)
        prev_button.clicked.connect(self.previous_file)
        next_button.clicked.connect(self.next_file)
        self.file_list.currentRowChanged.connect(self.load_file_by_index)
        layout.addWidget(load_button)
        layout.addWidget(self.file_list, stretch=1)
        layout.addWidget(prev_button)
        layout.addWidget(next_button)
        layout.addWidget(self.status_label)
        return panel

    def _build_center_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.addWidget(QLabel("Crop preview"))
        layout.addWidget(self.preview_label, stretch=1)
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Main display"))
        mode_row.addWidget(self.display_mode_combo)
        mode_row.addStretch(1)
        layout.addLayout(mode_row)
        layout.addWidget(QLabel("Left click adds/selects peak, right click deletes nearest peak"))
        layout.addWidget(self.wave_plot, stretch=1)
        return panel

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        form = QFormLayout()
        self.channel_combo = self._combo(["0", "1"], str(self.config.channel_index))
        self.type_combo = self._combo(["stft", "mel"], self.config.spectrogram_type)
        self.n_fft_combo = self._combo(["1024", "2048"], str(self.config.n_fft))
        self.f_max_combo = self._combo(["2000", "3000", "4000", "5000", "6000", "7000", "8000"], str(self.config.f_max))
        self.db_combo = self._combo(["-70,15", "-60,15", "-70,0", "-60,0"], f"{self.config.vmin:g},{self.config.vmax:g}")
        self.window_combo = self._combo(["0.6", "0.7", "0.8", "0.9", "1.0", "1.1", "1.2", "1.3", "1.4"], str(self.config.window_sec))
        self.image_size_combo = self._combo(["256", "512"], str(self.config.image_size))
        self.gray_check = QCheckBox()
        self.gray_check.setChecked(self.config.save_gray_png)
        self.color_check = QCheckBox()
        self.color_check.setChecked(self.config.save_color_preview)
        self.npy_check = QCheckBox()
        self.npy_check.setChecked(self.config.save_npy)
        form.addRow("channel_index", self.channel_combo)
        form.addRow("spectrogram_type", self.type_combo)
        form.addRow("n_fft", self.n_fft_combo)
        form.addRow("f_max", self.f_max_combo)
        form.addRow("vmin,vmax", self.db_combo)
        form.addRow("window_sec", self.window_combo)
        form.addRow("image_size", self.image_size_combo)
        form.addRow("save gray png", self.gray_check)
        form.addRow("save color preview", self.color_check)
        form.addRow("save npy", self.npy_check)
        layout.addLayout(form)

        buttons = [
            ("Apply settings", self.apply_settings),
            ("Save annotations", self.save_annotations),
            ("Export current file", self.export_current_file),
            ("Export all files", self.export_all_files),
            ("Load annotations", self.load_annotations),
            ("Save config json", self.save_config_dialog),
            ("Load config json", self.load_config_dialog),
            ("Auto detect peaks", self.auto_detect_peaks),
            ("Clear current peaks", self.clear_current_peaks),
            ("Delete selected peak", self.delete_selected_peak),
        ]
        for text, callback in buttons:
            button = QPushButton(text)
            button.clicked.connect(callback)
            layout.addWidget(button)
        layout.addStretch(1)
        return panel

    def _combo(self, values: list[str], current: str) -> QComboBox:
        combo = QComboBox()
        combo.addItems(values)
        index = combo.findText(current)
        if index >= 0:
            combo.setCurrentIndex(index)
        return combo

    def _bind_shortcuts(self) -> None:
        shortcuts = {
            "S": self.save_annotations,
            "N": self.next_file,
            "P": self.previous_file,
            "Delete": self.delete_selected_peak,
            "Ctrl+Z": self.undo_last_peak,
            "A": self.auto_detect_peaks,
            "E": self.export_current_file,
            "Left": lambda: self.adjust_selected_peak(-0.01),
            "Right": lambda: self.adjust_selected_peak(0.01),
            "Shift+Left": lambda: self.adjust_selected_peak(-0.10),
            "Shift+Right": lambda: self.adjust_selected_peak(0.10),
        }
        for key, callback in shortcuts.items():
            action = QAction(self)
            action.setShortcut(QKeySequence(key))
            action.triggered.connect(callback)
            self.addAction(action)

    def open_wav_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select wav folder", str(Path("data").resolve()))
        if not folder:
            return
        self.wav_files = find_wavs(folder)
        self.file_list.clear()
        for path in self.wav_files:
            item = QListWidgetItem(path.name)
            item.setToolTip(str(path))
            self.file_list.addItem(item)
        self.status_label.setText(f"Loaded {len(self.wav_files)} wav files")
        if self.wav_files:
            self.file_list.setCurrentRow(0)

    def load_file_by_index(self, index: int) -> None:
        if index < 0 or index >= len(self.wav_files):
            return
        self.current_index = index
        try:
            self.audio = load_wav(self.wav_files[index])
            self.selected_peak_index = -1
            self._plot_main_view()
            self._refresh_file_status()
            self._select_first_peak()
        except Exception as exc:
            self.status_label.setText(f"Error: {exc}")

    def previous_file(self) -> None:
        if self.current_index > 0:
            self.file_list.setCurrentRow(self.current_index - 1)

    def next_file(self) -> None:
        if self.current_index + 1 < len(self.wav_files):
            self.file_list.setCurrentRow(self.current_index + 1)

    def current_wav_path(self) -> Path | None:
        if 0 <= self.current_index < len(self.wav_files):
            return self.wav_files[self.current_index]
        return None

    def apply_settings(self) -> None:
        vmin_text, vmax_text = self.db_combo.currentText().split(",", maxsplit=1)
        self.config = GenerationConfig(
            channel_index=int(self.channel_combo.currentText()),
            spectrogram_type=self.type_combo.currentText(),
            n_fft=int(self.n_fft_combo.currentText()),
            hop_length=int(self.n_fft_combo.currentText()) // 4,
            f_max=int(self.f_max_combo.currentText()),
            vmin=float(vmin_text),
            vmax=float(vmax_text),
            window_sec=float(self.window_combo.currentText()),
            image_size=int(self.image_size_combo.currentText()),
            save_gray_png=self.gray_check.isChecked(),
            save_color_preview=self.color_check.isChecked(),
            save_npy=self.npy_check.isChecked(),
        ).normalized()
        self._plot_main_view()
        self._update_preview()
        self.status_label.setText("Settings applied")

    def _plot_main_view(self) -> None:
        self.wave_plot.clear()
        self.peak_lines.clear()
        self.region_items.clear()
        if self.audio is None:
            return
        channel_index = min(self.config.channel_index, self.audio.channels - 1)
        x = self.audio.channel(channel_index)
        duration = self.audio.duration_sec
        if self.display_mode_combo.currentText() == "spectrogram":
            image_array = display_spectrogram_uint8(x, self.audio.sample_rate, self.config)
            image_item = pg.ImageItem(image_array)
            image_item.setLookupTable(self._color_lookup_table())
            image_item.setRect(0, 0, duration, self.config.f_max)
            self.wave_plot.addItem(image_item)
            self.wave_plot.setLabel("left", "Frequency", units="Hz")
            self.wave_plot.setYRange(0, self.config.f_max, padding=0.0)
        else:
            times = np.arange(x.size) / self.audio.sample_rate
            self.wave_plot.plot(times, x, pen=pg.mkPen("#4c78a8", width=1))
            self.wave_plot.setLabel("left", "Amplitude")
            self.wave_plot.setYRange(float(np.min(x)), float(np.max(x)), padding=0.05)
        path = self.current_wav_path()
        if path is not None:
            for idx, beat in enumerate(self.store.get(path).beats):
                region = pg.LinearRegionItem(
                    [beat.peak_time_sec, beat.peak_time_sec + self.config.window_sec],
                    brush=(70, 130, 180, 45),
                    movable=False,
                )
                line = pg.InfiniteLine(pos=beat.peak_time_sec, angle=90, movable=True, pen=pg.mkPen("#e45756", width=2))
                line.sigPositionChangeFinished.connect(lambda line=line, idx=idx: self._move_peak(idx, float(line.value())))
                self.wave_plot.addItem(region)
                self.wave_plot.addItem(line)
                self.region_items.append(region)
                self.peak_lines.append(line)
        self.wave_plot.setXRange(0, duration, padding=0.01)
        self.wave_plot.getViewBox().setLimits(xMin=0, xMax=duration, yMin=None, yMax=None)

    def _color_lookup_table(self) -> np.ndarray:
        try:
            return pg.colormap.get(self.config.colormap).getLookupTable(0.0, 1.0, 256)
        except Exception:
            return pg.colormap.get("turbo", source="matplotlib").getLookupTable(0.0, 1.0, 256)

    def _apply_lookup_table(self, image_array: np.ndarray) -> np.ndarray:
        return colorize_uint8(image_array, self.config, auto_level=True)

    def _on_plot_clicked(self, event) -> None:  # noqa: ANN001 - pyqtgraph event type
        if self.audio is None or self.current_wav_path() is None:
            return
        mouse_point = self.wave_plot.plotItem.vb.mapSceneToView(event.scenePos())
        time_sec = max(0.0, min(float(mouse_point.x()), self.audio.duration_sec))
        if event.button() == Qt.LeftButton:
            nearest = self._nearest_peak_index(time_sec)
            beats = self.store.get(self.current_wav_path()).beats
            if nearest >= 0 and abs(beats[nearest].peak_time_sec - time_sec) <= 0.05:
                self.selected_peak_index = nearest
            else:
                self.store.add_peak(self.current_wav_path(), time_sec)
                self.selected_peak_index = self._nearest_peak_index(time_sec)
            self._plot_main_view()
            self._update_preview()
            self._refresh_file_status()
        elif event.button() == Qt.RightButton:
            index = self._nearest_peak_index(time_sec)
            self.store.delete_peak(self.current_wav_path(), index)
            self.selected_peak_index = -1
            self._plot_main_view()
            self._update_preview()
            self._refresh_file_status()

    def _nearest_peak_index(self, time_sec: float) -> int:
        path = self.current_wav_path()
        if path is None:
            return -1
        beats = self.store.get(path).beats
        if not beats:
            return -1
        distances = [abs(beat.peak_time_sec - time_sec) for beat in beats]
        return int(np.argmin(distances))

    def _move_peak(self, index: int, time_sec: float) -> None:
        path = self.current_wav_path()
        if path is None:
            return
        beats = self.store.get(path).beats
        if 0 <= index < len(beats):
            beats[index].peak_time_sec = round(max(0.0, float(time_sec)), 6)
            beats.sort(key=lambda beat: beat.peak_time_sec)
            self.selected_peak_index = self._nearest_peak_index(time_sec)
            self._plot_main_view()
            self._update_preview()

    def adjust_selected_peak(self, delta_sec: float) -> None:
        path = self.current_wav_path()
        if path is None or self.audio is None or self.selected_peak_index < 0:
            return
        beats = self.store.get(path).beats
        if self.selected_peak_index >= len(beats):
            return
        current = beats[self.selected_peak_index].peak_time_sec
        new_time = min(max(current + delta_sec, 0.0), self.audio.duration_sec)
        beats[self.selected_peak_index].peak_time_sec = round(new_time, 6)
        beats.sort(key=lambda beat: beat.peak_time_sec)
        self.selected_peak_index = self._nearest_peak_index(new_time)
        self._plot_main_view()
        self._update_preview()
        self.status_label.setText(f"Peak adjusted to {new_time:.3f} sec")

    def _select_first_peak(self) -> None:
        path = self.current_wav_path()
        if path is None:
            self.preview_label.setText("No file selected")
            return
        self.selected_peak_index = 0 if self.store.get(path).beats else -1
        self._update_preview()

    def _update_preview(self) -> None:
        path = self.current_wav_path()
        if self.audio is None or path is None:
            self.preview_label.setText("No file selected")
            return
        beats = self.store.get(path).beats
        if self.selected_peak_index < 0 or self.selected_peak_index >= len(beats):
            self.preview_label.setText("Click waveform to add peak")
            return
        try:
            signal = self.audio.channel(self.config.channel_index)
            preview_array = peak_spectrogram_uint8(signal, self.audio.sample_rate, beats[self.selected_peak_index].peak_time_sec, self.config)
            rgb = self._apply_lookup_table(preview_array)
            height, width, channels = rgb.shape
            qimage = QImage(rgb.data, width, height, channels * width, QImage.Format_RGB888).copy()
            pixmap = QPixmap.fromImage(qimage)
            self.preview_label.setPixmap(pixmap.scaled(self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        except Exception as exc:
            self.preview_label.setText(f"Preview error: {exc}")

    def _refresh_file_status(self) -> None:
        for idx, path in enumerate(self.wav_files):
            beats = self.store.get(path).beats
            item = self.file_list.item(idx)
            if item is None:
                continue
            suffix = f"  ({len(beats)} peaks)" if beats else "  (unprocessed)"
            item.setText(path.name + suffix)
            item.setForeground(QColor("darkgreen") if beats else QColor("black"))

    def save_annotations(self) -> None:
        self.apply_settings()
        write_annotations(self.store, self.config, self.output_dir)
        self.status_label.setText(f"Saved annotations to {self.output_dir}")

    def load_annotations(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load annotations", str(self.output_dir / "annotations"), "Annotations (*.csv *.json)")
        if not path:
            return
        if path.endswith(".json"):
            self.store = AnnotationStore.load_json(path)
        else:
            self.store = AnnotationStore.load_csv(path)
        self._plot_main_view()
        self._refresh_file_status()
        self._select_first_peak()
        self.status_label.setText(f"Loaded annotations: {path}")

    def save_config_dialog(self) -> None:
        self.apply_settings()
        path, _ = QFileDialog.getSaveFileName(self, "Save config", str(self.output_dir / "configs" / "generation_config.json"), "JSON (*.json)")
        if path:
            save_config(self.config, path)

    def load_config_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load config", str(self.output_dir / "configs"), "JSON (*.json)")
        if not path:
            return
        self.config = load_config(path)
        self._sync_controls_from_config()
        self._plot_main_view()
        self._update_preview()

    def _sync_controls_from_config(self) -> None:
        for combo, value in [
            (self.channel_combo, str(self.config.channel_index)),
            (self.type_combo, self.config.spectrogram_type),
            (self.n_fft_combo, str(self.config.n_fft)),
            (self.f_max_combo, str(self.config.f_max)),
            (self.db_combo, f"{self.config.vmin:g},{self.config.vmax:g}"),
            (self.window_combo, str(self.config.window_sec)),
            (self.image_size_combo, str(self.config.image_size)),
        ]:
            index = combo.findText(value)
            if index >= 0:
                combo.setCurrentIndex(index)
        self.gray_check.setChecked(self.config.save_gray_png)
        self.color_check.setChecked(self.config.save_color_preview)
        self.npy_check.setChecked(self.config.save_npy)

    def export_current_file(self) -> None:
        self.apply_settings()
        path = self.current_wav_path()
        if path is None:
            return
        rows = export_file_annotations(self.store, path, self.config, self.output_dir)
        write_annotations(self.store, self.config, self.output_dir)
        self.status_label.setText(f"Exported current file: {sum(row['status'] == 'ok' for row in rows)} images")

    def export_all_files(self) -> None:
        self.apply_settings()
        write_annotations(self.store, self.config, self.output_dir)
        rows = export_all_annotations(self.store, self.config, self.output_dir)
        errors = sum(row["status"] != "ok" for row in rows)
        self.status_label.setText(f"Exported all: {sum(row['status'] == 'ok' for row in rows)} images, errors={errors}")

    def auto_detect_peaks(self) -> None:
        path = self.current_wav_path()
        if self.audio is None or path is None:
            return
        self.apply_settings()
        peaks = detect_peaks(self.audio.channel(self.config.channel_index), self.audio.sample_rate)
        item = self.store.get(path)
        existing = {round(beat.peak_time_sec, 3) for beat in item.beats}
        for peak in peaks:
            if round(float(peak), 3) not in existing:
                item.beats.append(BeatAnnotation(float(peak)))
        item.beats.sort(key=lambda beat: beat.peak_time_sec)
        self.selected_peak_index = 0 if item.beats else -1
        self._plot_main_view()
        self._update_preview()
        self._refresh_file_status()
        self.status_label.setText(f"Detected {len(peaks)} peak candidates")

    def clear_current_peaks(self) -> None:
        path = self.current_wav_path()
        if path is None:
            return
        self.store.get(path).beats.clear()
        self.selected_peak_index = -1
        self._plot_main_view()
        self._update_preview()
        self._refresh_file_status()

    def delete_selected_peak(self) -> None:
        path = self.current_wav_path()
        if path is None or self.selected_peak_index < 0:
            return
        self.store.delete_peak(path, self.selected_peak_index)
        self.selected_peak_index = -1
        self._plot_main_view()
        self._update_preview()
        self._refresh_file_status()

    def undo_last_peak(self) -> None:
        path = self.current_wav_path()
        if path is None:
            return
        item = self.store.get(path)
        if item.beats:
            item.beats.pop()
        self.selected_peak_index = -1
        self._plot_main_view()
        self._update_preview()
        self._refresh_file_status()

    def closeEvent(self, event) -> None:  # noqa: N802, ANN001 - Qt override
        reply = QMessageBox.question(
            self,
            "Save before exit?",
            "Save current annotations and generation config before closing?",
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
        )
        if reply == QMessageBox.Cancel:
            event.ignore()
            return
        if reply == QMessageBox.Yes:
            self.save_annotations()
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    pg.setConfigOptions(imageAxisOrder="row-major")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
