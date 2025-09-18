import sys
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QSplashScreen, QProgressBar, QVBoxLayout
import os
import time
import csv
import io
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QFileDialog, QLabel,
    QMenu, QMenuBar, QStatusBar,
    QMessageBox, QProgressDialog, QSplitter, QSizePolicy,
    QWidget, QVBoxLayout, QTextEdit, QInputDialog
)
from PySide6.QtGui import QAction, QPixmap, QImage
from PySide6.QtCore import Qt, QThread, Signal, Slot

from scipy import ndimage as ndi
from skimage import morphology, measure, filters, segmentation

# ReportLab imports for PDF generation (REMOVED)
# try:
#     from reportlab.lib.pagesizes import letter
#     from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
#     from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
#     from reportlab.lib import colors
#     from reportlab.lib.units import inch
# except ImportError:
#     SimpleDocTemplate = None

# -----------------------
# Image utilities (robust)
# -----------------------
def color_deconvolution(image):
    img = image.astype(np.float32)
    # optical density (avoid zeros)
    OD = -np.log((img + 1.0) / 255.0 + 1e-8)

    # stain vectors (empirical defaults)
    H = np.array([0.65, 0.70, 0.29], dtype=np.float32)
    D = np.array([0.27, 0.57, 0.78], dtype=np.float32)
    R = np.cross(H, D).astype(np.float32)

    stain_matrix = np.vstack([H, D, R])
    # normalize rows
    stain_matrix = stain_matrix / (np.linalg.norm(stain_matrix, axis=1)[:, None] + 1e-12)

    # deconvolution (pixels x 3) dot pinv(stain_matrix).T -> (pixels x 3)
    try:
        pinv = np.linalg.pinv(stain_matrix)
        deconv = np.dot(OD.reshape((-1, 3)), pinv.T)
        deconv = deconv.reshape(image.shape[0], image.shape[1], 3)
    except np.linalg.LinAlgError:
        # fallback to grayscale channels if pinv fails
        gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        return gray, gray, gray

    # normalize each channel to 0..1 (robust against constant images)
    chans = []
    for i in range(3):
        c = deconv[..., i]
        mn = np.nanmin(c)
        mx = np.nanmax(c)
        if mx - mn < 1e-12:
            norm = np.zeros_like(c)
        else:
            norm = (c - mn) / (mx - mn)
        chans.append(norm)
    return chans[0], chans[1], chans[2]


def segment_simple_objects(mask, use_adaptive_threshold=True):
    """
    Performs the simple connected components segmentation used for the main count.
    Returns the objects' region properties and the method used.
    """
    if mask is None:
        return [], (None, "")

    img_u8 = np.clip((mask * 255.0), 0, 255).astype(np.uint8)

    if use_adaptive_threshold:
        method = "Adaptive (Sauvola)"
        try:
            th = filters.threshold_sauvola(img_u8, window_size=25)
            _, binary = cv2.threshold(img_u8, int(th), 255, cv2.THRESH_BINARY)
        except Exception:
            _, binary = cv2.threshold(img_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            method = "Global (Otsu fallback)"
    else:
        method = "Global (Otsu)"
        try:
            _, binary = cv2.threshold(img_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        except Exception:
            th = int(img_u8.mean())
            _, binary = cv2.threshold(img_u8, th, 255, cv2.THRESH_BINARY)

    # remove tiny objects
    binary_bool = morphology.remove_small_objects(binary.astype(bool), min_size=30)
    binary_u8 = (binary_bool * 255).astype(np.uint8)

    # Label connected components
    labels = measure.label(binary_u8, background=0)

    # Compute region properties for the detected components
    props = measure.regionprops(labels, intensity_image=mask)

    return props, (binary_bool, method)


def count_cells(mask, use_adaptive_threshold=True):
    """
    Simple count based on thresholding the mask channel and connected components counting.
    Returns: count, method_used, binary_mask
    """
    props, (binary_mask, method) = segment_simple_objects(mask, use_adaptive_threshold)
    return len(props), method, binary_mask


def get_morphological_stats_from_props(props, h_binary=None):
    """
    Computes mean/median morphological statistics from a list of regionprops.
    If h_binary (Hematoxylin nuclear mask) is provided, it calculates N/C ratio for each DAB object.
    """
    if not props:
        return {}

    # Extract properties
    areas = np.array([p.area for p in props])

    # Circularity: C = 4 * pi * area / perimeter^2
    perimeters = np.array([p.perimeter for p in props])
    valid_perimeters = perimeters > 0
    circularities = np.full_like(areas, np.nan, dtype=float)
    if valid_perimeters.any():
        circularities[valid_perimeters] = (4 * np.pi * areas[valid_perimeters]) / (perimeters[valid_perimeters] ** 2)

    eccentricities = np.array([p.eccentricity for p in props])
    solidities = np.array([p.solidity for p in props])

    # Calculate N/C ratio if h_binary (nuclear mask) is provided
    nc_ratios = np.array([], dtype=float)
    if h_binary is not None:
        ratios = []
        for p in props:
            # 1. DAB Object Area (Cell/Cytoplasm + Nucleus)
            cell_area = p.area

            # 2. Nuclear Area (pixels from H-mask that overlap the DAB object)
            coords = p.coords
            h_pixels_in_p = h_binary[coords[:, 0], coords[:, 1]]
            nuclear_area = np.sum(h_pixels_in_p)

            # 3. Cytoplasmic Area (Cell Area - Nuclear Area)
            cytoplasmic_area = cell_area - nuclear_area

            # 4. N/C Ratio (Ratio of Nuclear Area to Cytoplasmic Area)
            if cytoplasmic_area > 0:
                ratio = nuclear_area / cytoplasmic_area
                ratios.append(ratio)
            else:
                # Handle cases where cytoplasm is zero (e.g., highly compressed cells or full nuclear stain)
                ratios.append(np.nan)

        nc_ratios = np.array(ratios)

    # Compute stats (Mean and Median)
    stats = {
        "count": len(props),
        "Size (Area)": {"mean": np.mean(areas), "median": np.median(areas)},
        "Circularity": {"mean": np.nanmean(circularities), "median": np.nanmedian(circularities)},
        "Eccentricity": {"mean": np.mean(eccentricities), "median": np.median(eccentricities)},
        "Solidity": {"mean": np.mean(solidities), "median": np.nanmedian(solidities)},
    }

    if nc_ratios.size > 0:
        stats["N/C Ratio"] = {"mean": np.nanmean(nc_ratios), "median": np.nanmedian(nc_ratios)}

    return stats


def classify_intensity(values):
    """
    Given 1D intensity values in 0..1, returns low/medium/high counts.
    """
    vals = np.asarray(values)
    low = int(np.sum(vals < 0.33))
    medium = int(np.sum((vals >= 0.33) & (vals < 0.66)))
    high = int(np.sum(vals >= 0.66))
    return low, medium, high


def object_intensity_categories(props):
    """Given a list of regionprops (with mean_intensity), compute low/med/high counts."""
    if not props:
        return (0, 0, 0)
    means = np.array([p.mean_intensity for p in props])
    if means.max() > 1.0 or means.min() < 0.0:
        mn, mx = means.min(), means.max()
        if mx - mn < 1e-12:
            means_norm = np.ones_like(means) * 0.5
        else:
            means_norm = (means - mn) / (mx - mn)
    else:
        means_norm = means
    return classify_intensity(means_norm)


# -----------------------
# Automated Scoring System
# -----------------------
def calculate_h_score_or_ki67(h_props, d_props):
    """
    Calculates the percentage of positive (DAB) cells and a pseudo H-Score
    based on the intensity of the DAB objects that overlap a nucleus (H-props).

    Returns: Ki67_percent, H_Score_value
    """
    total_nuclei = len(h_props)
    if total_nuclei == 0:
        return 0.0, 0.0

    # 1. Identify positive nuclei (DAB objects overlapping H objects)
    # This is a simplification; a proper analysis would require merging objects.
    positive_nuclei_means = []

    # Use bounding box of DAB objects to check overlap with H centroids
    h_centroids = np.array([p.centroid for p in h_props])

    for d_p in d_props:
        # Check proximity to a nucleus (H centroid)
        d_centroid = d_p.centroid

        dist_sq = np.sum((h_centroids - d_centroid) ** 2, axis=1)
        # Find the closest nucleus. If very close (e.g., distance < 10 pixels), consider it positive.
        if dist_sq.min() < 100: # 10 pixel radius threshold
            # Use the intensity of the DAB object (0=low, 1=high)
            positive_nuclei_means.append(d_p.mean_intensity)

    # 2. Score Calculation
    positive_count = len(positive_nuclei_means)
    ki67_percent = (positive_count / total_nuclei) * 100 if total_nuclei > 0 else 0.0

    if positive_count == 0:
        return 0.0, 0.0

    # Normalize intensity means (0..1) for classification
    means = np.array(positive_nuclei_means)

    # Handle case where min==max
    if np.max(means) == np.min(means):
        means_norm = np.ones_like(means) * 0.5 # Default to medium if all are the same
    else:
        means_norm = (means - np.min(means)) / (np.max(means) - np.min(means) + 1e-12)

    # Classify positive cells by intensity
    low_pos = np.sum(means_norm < 0.33)
    med_pos = np.sum((means_norm >= 0.33) & (means_norm < 0.66))
    high_pos = np.sum(means_norm >= 0.66)

    # Calculate H-Score (0-300 range)
    perc_low = low_pos / positive_count
    perc_med = med_pos / positive_count
    perc_high = high_pos / positive_count

    # H = 3 * (% High) + 2 * (% Med) + 1 * (% Low)
    h_score = int(round(perc_low * 100 * 1 + perc_med * 100 * 2 + perc_high * 100 * 3))

    return ki67_percent, h_score

def score_her2(d_props):
    """
    Estimates a HER2 score (0, 1+, 2+, 3+) based on the percentage of DAB-positive
    objects and a simplified estimation of membrane staining completeness/intensity.
    This is highly simplified and illustrative.
    """
    if not d_props:
        return "0 (Negative)", "0%"

    positive_cells = len(d_props)
    total_cells = positive_cells # Simplified: assume all H objects are total cells

    total_nuclei = total_cells
    if total_nuclei == 0:
        return "0 (Negative)", "0%"

    means = np.array([p.mean_intensity for p in d_props])

    perc_positive = (positive_cells / total_nuclei) * 100 if total_nuclei > 0 else 0

    max_intensity = np.max(means) if means.size > 0 else 0

    if perc_positive < 10:
        score = "0"
        status = "Negative"
    elif 10 <= perc_positive < 30 and max_intensity < 0.5:
        score = "1+"
        status = "Negative"
    elif 10 <= perc_positive < 30 and max_intensity >= 0.5:
        score = "2+"
        status = "Equivocal"
    elif 30 <= perc_positive < 70 and max_intensity < 0.5:
        score = "2+"
        status = "Equivocal"
    elif perc_positive >= 70 and max_intensity >= 0.66:
        score = "3+"
        status = "Positive"
    elif perc_positive >= 30 and max_intensity >= 0.5:
        score = "3+"
        status = "Positive"
    else:
        score = "1+"
        status = "Negative"

    return f"{score} ({status})", f"{perc_positive:.1f}%"

def score_er_pr(h_props, d_props):
    """
    Scores ER/PR using the Ki67/H-Score logic and applies the standard clinical cutoff.

    Returns: Score_Percent, H_Score_value, Clinical_Call
    """
    ki67_percent, h_score = calculate_h_score_or_ki67(h_props, d_props)

    # Standard clinical cutoff for ER/PR is usually >1% positive nuclei
    if ki67_percent > 1.0:
        clinical_call = "Positive"
    else:
        clinical_call = "Negative"

    return f"{ki67_percent:.1f}%", h_score, clinical_call

# -----------------------
# Batch worker (Uses different, robust logic for segmentation which is kept separate)
# -----------------------
class BatchWorker(QThread):
    progress = Signal(int)
    result = Signal(str, dict)
    finished_all = Signal()

    def __init__(self, files, min_size=30):
        super().__init__()
        self.files = files
        self.min_size = min_size
        self._stopped = False

    def stop(self):
        self._stopped = True

    def run(self):
        total = len(self.files)
        for idx, path in enumerate(self.files, start=1):
            if self._stopped:
                break
            stats = {}
            try:
                img = cv2.imread(path)
                if img is None:
                    stats = {"error": "unreadable file"}
                    self.result.emit(path, stats)
                    self.progress.emit(int(100 * idx / total))
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                h, d, r = color_deconvolution(img)

                # Batch worker logic remains with robust segmentation for object stats
                try:
                    th_h = filters.threshold_sauvola((h * 255).astype(np.uint8), window_size=25)
                    bin_h = h > (th_h / 255.0)
                except Exception:
                    bin_h = h > filters.threshold_otsu(h)

                try:
                    th_d = filters.threshold_sauvola((d * 255).astype(np.uint8), window_size=25)
                    bin_d = d > (th_d / 255.0)
                except Exception:
                    bin_d = d > filters.threshold_otsu(d)

                # watershed to separate clumps
                def label_and_props(binary, intensity):
                    if not binary.any():
                        return [], np.zeros(binary.shape, dtype=np.int32)
                    distance = ndi.distance_transform_edt(binary.astype(np.uint8))
                    local_max = morphology.local_maxima(distance)
                    markers, _ = ndi.label(local_max)
                    labels = segmentation.watershed(-distance, markers, mask=binary)
                    props = measure.regionprops(labels, intensity_image=intensity)
                    # filter small / low solidity objects
                    props_f = [p for p in props if p.area >= 30 and getattr(p, "solidity", 1.0) >= 0.3]
                    return props_f, labels

                h_props, _ = label_and_props(bin_h, h)
                d_props, _ = label_and_props(bin_d, d)

                # Calculate Scores for batch export
                ki67_percent, h_score = calculate_h_score_or_ki67(h_props, d_props)
                her2_score, her2_perc = score_her2(d_props)
                er_pr_perc, er_pr_h_score, er_pr_call = score_er_pr(h_props, d_props)

                h_cnt = len(h_props)
                d_cnt = len(d_props)
                stats = {
                    "hematoxylin_count": int(h_cnt),
                    "dab_count": int(d_cnt),
                    "hematoxylin_intensity": object_intensity_categories(h_props),
                    "dab_intensity": object_intensity_categories(d_props),
                    "ki67_percent": ki67_percent,
                    "h_score": h_score,
                    "her2_score": her2_score.split()[0], # Just the score (0, 1+, 2+, 3+)
                }
                self.result.emit(path, stats)
            except Exception as e:
                self.result.emit(path, {"error": str(e)})
            self.progress.emit(int(100 * idx / total))
        self.finished_all.emit()


# -----------------------
# MainWindow
# -----------------------
class MainWindow(QMainWindow):

    def plot_rgb_histogram(self):
        """
        Plot the RGB histogram of the currently loaded image.
        """
        import matplotlib.pyplot as plt
        from PySide6.QtWidgets import QMessageBox
        if self.image is None:
            QMessageBox.warning(self, "No image loaded", "Please load an image first.")
            return
        img = self.image
        if img.ndim == 2:
            # Grayscale image
            plt.figure(figsize=(8, 5))
            plt.hist(img.flatten(), bins=50, color='gray', alpha=0.7)
            plt.title("Grayscale Histogram")
            plt.xlabel("Intensity")
            plt.ylabel("Pixel Count")
            plt.grid(True, alpha=0.2)
            plt.tight_layout()
            plt.show()
            return
        # Color image
        colors = ("red", "green", "blue")
        channel_ids = (0, 1, 2)
        plt.figure(figsize=(8, 5))
        for channel_id, color in zip(channel_ids, colors):
            channel = img[..., channel_id].flatten()
            plt.hist(channel, bins=50, color=color, alpha=0.5, label=f"{color.upper()}")
        plt.title("RGB Histogram")
        plt.xlabel("Intensity")
        plt.ylabel("Pixel Count")
        plt.legend()
        plt.grid(True, alpha=0.2)
        plt.tight_layout()
        plt.show()

    def plot_intensity_distribution(self):
        """
        Plot the intensity distribution of the current mask/channel (H, D, or R).
        User selects which channel to plot.
        """
        import matplotlib.pyplot as plt
        from PySide6.QtWidgets import QMessageBox
        if self.image is None:
            QMessageBox.warning(self, "No image loaded", "Please load an image first.")
            return

        # Ask user which channel to plot
        from PySide6.QtWidgets import QInputDialog
        channels = []
        if self.h is not None:
            channels.append("Hematoxylin (H)")
        if self.d is not None:
            channels.append("DAB (D)")
        if self.r is not None:
            channels.append("Residual (R)")
        if not channels:
            QMessageBox.warning(self, "No channels", "No mask channels available to plot.")
            return
        channel_name, ok = QInputDialog.getItem(self, "Select Channel", "Channel:", channels, 0, False)
        if not ok:
            return
        if channel_name.startswith("Hematoxylin"):
            data = self.h
        elif channel_name.startswith("DAB"):
            data = self.d
        elif channel_name.startswith("Residual"):
            data = self.r
        else:
            QMessageBox.warning(self, "Invalid selection", "Unknown channel selected.")
            return

        # Flatten and plot histogram
        arr = data.flatten()
        arr = arr[np.isfinite(arr)]
        plt.figure(figsize=(8, 5))
        plt.hist(arr, bins=50, color="#2d7bb6", alpha=0.8)
        plt.title(f"Intensity Distribution - {channel_name}")
        plt.xlabel("Normalized Intensity")
        plt.ylabel("Pixel Count")
        plt.grid(True, alpha=0.2)
        plt.tight_layout()
        plt.show()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and url.toLocalFile().lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and url.toLocalFile().lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
                    self.load_image(url.toLocalFile())
                    break
        event.acceptProposedAction()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("BioPixel")
        from PySide6.QtGui import QIcon
        self.setWindowIcon(QIcon("media/logos.ico"))

        screen = QApplication.primaryScreen().geometry()
        window_width = int(screen.width() * 0.7)
        window_height = int(screen.height() * 0.7)
        x = int((screen.width() - window_width) / 2)
        y = int((screen.height() - window_height) / 2)
        self.setGeometry(x, y, window_width, window_height)

        # 1. Central Image Label (Left/Main Area)
        self.image_label = QLabel("Open an image or folder to start")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )

        # 2. Info Panel Widget (Right Area)
        self.detailed_log = QTextEdit()
        self.detailed_log.setReadOnly(True)
        self.detailed_log.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.detailed_log.setMinimumWidth(250)
        self.detailed_log.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )

        self.info_panel = QWidget()
        self.info_panel.setLayout(QVBoxLayout())
        self.info_panel.layout().setContentsMargins(5, 5, 5, 5)
        self.info_panel.layout().addWidget(self.detailed_log)

        # 3. Splitter (Horizontal orientation for side-by-side layout)
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.image_label)
        splitter.addWidget(self.info_panel)

        # Set initial sizes: 70% for image (left), 30% for info panel (right)
        splitter.setSizes([700, 300])
        self.setCentralWidget(splitter)

        self.setStatusBar(QStatusBar(self))
        self.setAcceptDrops(True)

        self.use_adaptive_threshold = True

        self._create_menus()

        self.image = None
        self.h = None
        self.d = None
        self.r = None
        self.current_file = None
        self.h_props = [] # Store H props for density map and scoring
        self.d_props = [] # Store D props for density map and scoring
        self.h_binary = None # Store H binary mask for N/C ratio calculation
        self.d_binary = None # Store D binary mask for visualization
        self.h_method = ""
        self.d_method = ""
        self.h_morph_stats = {}
        self.d_morph_stats = {}

        self.worker = None
        self.progress_dialog = None

    def resizeEvent(self, event):
        if self.image is not None:
            self._update_image_display()
        super().resizeEvent(event)

    def _update_image_display(self):
        if self.image is None:
            return

        h_img, w_img, ch = self.image.shape
        qimg = QImage(self.image.data, w_img, h_img, ch * w_img, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg)
        self.image_label.setPixmap(pix.scaled(self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    # -----------------------
    # Menus
    # -----------------------
    def _create_menus(self):
        mb = QMenuBar(self)
        self.setMenuBar(mb)

        # File Menu
        file_menu = QMenu("File", self); mb.addMenu(file_menu)
        open_action = QAction("Open Image...", self); open_action.triggered.connect(self.open_image)
        open_folder = QAction("Open Folder (batch)...", self); open_folder.triggered.connect(self.open_folder)
        export_csv = QAction("Export CSV report (current)...", self); export_csv.triggered.connect(self.export_csv)
        # export_pdf = QAction("Export PDF Report...", self); export_pdf.triggered.connect(self.export_pdf_report) # REMOVED PDF ACTION
        file_menu.addAction(open_action)
        file_menu.addAction(open_folder)
        file_menu.addSeparator()
        file_menu.addAction(export_csv)
        # file_menu.addAction(export_pdf) # REMOVED PDF ACTION
        file_menu.addSeparator()
        exit_action = QAction("Exit", self); exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # Scoring Menu
        scoring_menu = QMenu("Scoring", self); mb.addMenu(scoring_menu)
        scoring_menu.addAction(QAction("Score Ki67 / H-Score", self, triggered=self.run_ki67_score))
        scoring_menu.addAction(QAction("Score ER / PR", self, triggered=self.run_er_pr_score))
        scoring_menu.addAction(QAction("Score HER2 (Est.)", self, triggered=self.run_her2_score))

        # Options Menu
        options_menu = QMenu("Options", self); mb.addMenu(options_menu)
        self.adaptive_threshold_action = QAction("Use Adaptive Threshold", self, checkable=True)
        self.adaptive_threshold_action.setChecked(self.use_adaptive_threshold)
        self.adaptive_threshold_action.triggered.connect(self._toggle_adaptive_threshold)
        options_menu.addAction(self.adaptive_threshold_action)

        # Density Maps Submenu
        density_map_menu = QMenu("Density Maps", self); options_menu.addMenu(density_map_menu)
        density_map_h_action = QAction("Show Hematoxylin Density Map", self); density_map_h_action.triggered.connect(self.plot_h_density_map)
        density_map_menu.addAction(density_map_h_action)
        density_map_d_action = QAction("Show DAB Density Map", self); density_map_d_action.triggered.connect(self.plot_dab_density_map)
        density_map_menu.addAction(density_map_d_action)

        # Masks Menu
        masks_menu = QMenu("Masks", self); mb.addMenu(masks_menu)
        masks_menu.addAction(QAction("Show Hematoxylin", self, triggered=self.show_hematoxylin_mask))
        masks_menu.addAction(QAction("Show DAB", self, triggered=self.show_dab_mask))
        masks_menu.addAction(QAction("Show Residual", self, triggered=self.show_residual_mask))

        # Plots Menu
        plots_menu = QMenu("Plots", self); mb.addMenu(plots_menu)
        plots_menu.addAction(QAction("Intensity distribution", self, triggered=self.plot_intensity_distribution))
        plots_menu.addAction(QAction("RGB histogram", self, triggered=self.plot_rgb_histogram))
        plots_menu.addAction(QAction("H vs D scatter", self, triggered=self.plot_scatter))
        ipcm = QMenu("Intensity per class", self); plots_menu.addMenu(ipcm)
        ipcm.addAction(QAction("Both", self, triggered=self.plot_intensity_per_class))
        ipcm.addAction(QAction("Hematoxylin only", self, triggered=self.plot_intensity_per_class_h))
        ipcm.addAction(QAction("DAB only", self, triggered=self.plot_intensity_per_class_d))

        # Help Menu
        help_menu = QMenu("Help", self); mb.addMenu(help_menu)
        help_menu.addAction(QAction("About", self, triggered=self.show_about))

    def _toggle_adaptive_threshold(self, checked):
        """Toggles the adaptive threshold setting."""
        self.use_adaptive_threshold = checked
        if self.current_file:
            self.load_image(self.current_file)

    # -----------------------
    # Load / Display
    # -----------------------
    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.png *.jpg *.tif *.tiff *.bmp)")
        if not path:
            return
        self.load_image(path)

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Open Folder")
        if not folder:
            return

        files = sorted([str(p) for p in Path(folder).glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")])
        if not files:
            QMessageBox.warning(self, "No images", "No images found in folder.")
            return

        csv_path, _ = QFileDialog.getSaveFileName(self, "Save CSV report as...", "report.csv", "CSV files (*.csv)")
        if not csv_path:
            return

        self.detailed_log.clear() # Clear log before starting batch

        self.progress_dialog = QProgressDialog("Processing images...", "Cancel", 0, 100, self)
        self.progress_dialog.setWindowTitle("Batch processing")
        self.progress_dialog.setModal(True)
        self.worker = BatchWorker(files)
        self.worker.progress.connect(self._on_batch_progress)
        self.worker.result.connect(self._on_batch_result)
        self.worker.finished_all.connect(self._on_batch_finished)
        self._batch_csv_path = csv_path
        with open(self._batch_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "hematoxylin_count", "dab_count", "hematoxylin_low", "hematoxylin_med", "hematoxylin_high", "dab_low", "dab_med", "dab_high", "ki67_percent", "h_score", "her2_score"])
        self.detailed_log.append(f"Starting batch process on {len(files)} files...")
        self.detailed_log.ensureCursorVisible()
        self.worker.start()
        self.progress_dialog.exec()

    @Slot(int)
    def _on_batch_progress(self, pct):
        if self.progress_dialog:
            self.progress_dialog.setValue(pct)
            QApplication.processEvents()
            if self.progress_dialog.wasCanceled() and self.worker:
                self.worker.stop()

    @Slot(str, dict)
    def _on_batch_result(self, filename, stats):
        if "error" in stats:
            self.detailed_log.append(f"[ERROR] {os.path.basename(filename)}: {stats['error']}")
            return
        h_low, h_med, h_high = stats["hematoxylin_intensity"]
        d_low, d_med, d_high = stats["dab_intensity"]

        with open(self._batch_csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                filename,
                stats["hematoxylin_count"],
                stats["dab_count"],
                h_low, h_med, h_high,
                d_low, d_med, d_high,
                f"{stats['ki67_percent']:.2f}",
                stats["h_score"],
                stats["her2_score"]
            ])

        self.detailed_log.append(f"Processed: {os.path.basename(filename)} | H={stats['hematoxylin_count']} D={stats['dab_count']} | Ki67={stats['ki67_percent']:.1f}%")
        self.detailed_log.ensureCursorVisible()

    @Slot()
    def _on_batch_finished(self):
        if self.progress_dialog:
            self.progress_dialog.close()
        self.detailed_log.append("Batch processing finished.")
        self.detailed_log.ensureCursorVisible()

    def load_image(self, path):
        img = cv2.imread(path)
        if img is None:
            QMessageBox.critical(self, "Error", f"Could not read {path}")
            return
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.image = img
        self.current_file = path
        self.statusBar().showMessage(f"Loaded: {os.path.basename(path)}")

        self.detailed_log.clear() # Clear log for new image

        t0 = time.time()
        self.h, self.d, self.r = color_deconvolution(self.image)

        # 1. Segment objects using the simple method - returns props AND binary mask
        h_props, (h_binary, h_method) = segment_simple_objects(self.h, self.use_adaptive_threshold)
        d_props, (d_binary, d_method) = segment_simple_objects(self.d, self.use_adaptive_threshold)

        self.h_props = h_props # Save props for density map and scoring
        self.d_props = d_props # Save props for density map and scoring
        self.h_binary = h_binary
        self.d_binary = d_binary
        self.h_method = h_method
        self.d_method = d_method

        h_count = len(h_props)
        d_count = len(d_props)

        # 2. Get morphological measurements
        h_morph_stats = get_morphological_stats_from_props(h_props)
        # Pass the Hematoxylin binary mask to calculate N/C ratio for DAB objects
        d_morph_stats = get_morphological_stats_from_props(d_props, h_binary=h_binary)

        self.h_morph_stats = h_morph_stats
        self.d_morph_stats = d_morph_stats

        t1 = time.time()

        # Log detailed info
        self.detailed_log.append(f"Loaded: {os.path.basename(path)}")
        self.detailed_log.append(f"Processing Time: {t1-t0:.2f} seconds")

        # 1. Simple Counts
        self.detailed_log.append(f"<br>Cell Counts (Method: {h_method})")
        self.detailed_log.append(f"Hematoxylin Count: {h_count}")
        self.detailed_log.append(f"DAB Count: {d_count}")

        # 2. Morphological Measurements (Using Markdown list structure for indentation)
        self.detailed_log.append("<br>Morphological Measurements (Analyzed Objects)")

        if h_morph_stats:
            self.detailed_log.append(f"Hematoxylin Objects Analyzed: {h_morph_stats['count']}")
            self.detailed_log.append(f"* Size (Area): Mean={h_morph_stats['Size (Area)']['mean']:.1f}, Median={h_morph_stats['Size (Area)']['median']:.1f}")
            self.detailed_log.append(f"* Circularity: Mean={h_morph_stats['Circularity']['mean']:.2f}, Median={h_morph_stats['Circularity']['median']:.2f}")
            self.detailed_log.append(f"* Eccentricity: Mean={h_morph_stats['Eccentricity']['mean']:.2f}, Median={h_morph_stats['Eccentricity']['median']:.2f}")
            self.detailed_log.append(f"* Solidity: Mean={h_morph_stats['Solidity']['mean']:.2f}, Median={h_morph_stats['Solidity']['median']:.2f}")
        else:
            self.detailed_log.append(f"Hematoxylin Objects: No objects found for detailed analysis.")

        if d_morph_stats:
            self.detailed_log.append(f"DAB Objects Analyzed: {d_morph_stats['count']}")
            self.detailed_log.append(f"* Size (Area): Mean={d_morph_stats['Size (Area)']['mean']:.1f}, Median={d_morph_stats['Size (Area)']['median']:.1f}")
            self.detailed_log.append(f"* Circularity: Mean={d_morph_stats['Circularity']['mean']:.2f}, Median={d_morph_stats['Circularity']['median']:.2f}")
            self.detailed_log.append(f"* Eccentricity: Mean={d_morph_stats['Eccentricity']['mean']:.2f}, Median={d_morph_stats['Eccentricity']['median']:.2f}")
            self.detailed_log.append(f"* Solidity: Mean={d_morph_stats['Solidity']['mean']:.2f}, Median={d_morph_stats['Solidity']['median']:.2f}")

            if "N/C Ratio" in d_morph_stats:
                self.detailed_log.append(f"* N/C Ratio: Mean={d_morph_stats['N/C Ratio']['mean']:.2f}, Median={d_morph_stats['N/C Ratio']['median']:.2f}")
        else:
            self.detailed_log.append(f"DAB Objects: No objects found for detailed analysis.")

        self.detailed_log.ensureCursorVisible()

        self._update_image_display()

    # -----------------------
    # Automated Scoring Methods
    # -----------------------
    def _check_props(self):
        if self.image is None or not self.h_props or not self.d_props:
            QMessageBox.warning(self, "Scoring Error", "Please load an image and ensure both Hematoxylin (H) and DAB (D) cells are detected before running scores.")
            return False
        return True

    def run_ki67_score(self):
        if not self._check_props(): return

        ki67_percent, h_score = calculate_h_score_or_ki67(self.h_props, self.d_props)

        msg = (
            f"Ki67 Proliferation Score\n"
            f"---------------------------------\n"
            f"**Total Nuclei (H):** {len(self.h_props)}\n"
            f"**Percentage of Positive Nuclei (DAB):** {ki67_percent:.1f}%\n"
            f"**H-Score (0-300):** {h_score}\n"
            f"---------------------------------\n"
            f"**Interpretation:**\n"
            f"Ki67 is often interpreted as low (e.g., <10-20%) or high (e.g., >20-30%).\n"
            f"This score suggests {'High Proliferation' if ki67_percent > 20 else 'Low/Moderate Proliferation'}.\n"
        )
        QMessageBox.information(self, "Ki67 Score", msg)
        self.detailed_log.append(f"<br>Ki67 Score: {ki67_percent:.1f}% (H-Score: {h_score})")

    def run_er_pr_score(self):
        if not self._check_props(): return

        score_perc, h_score, clinical_call = score_er_pr(self.h_props, self.d_props)

        msg = (
            f"Estrogen Receptor (ER) / Progesterone Receptor (PR) Score\n"
            f"---------------------------------\n"
            f"**Positive Nuclei Percentage:** {score_perc}\n"
            f"**H-Score (0-300):** {h_score}\n"
            f"---------------------------------\n"
            f"**Clinical Call (>1% is Positive):** {clinical_call}\n"
        )
        QMessageBox.information(self, "ER/PR Score", msg)
        self.detailed_log.append(f"<br>ER/PR Score: {clinical_call} ({score_perc}, H-Score: {h_score})")

    def run_her2_score(self):
        if not self._check_props(): return

        her2_score, her2_perc = score_her2(self.d_props)
        score_val, status = her2_score.split()

        msg = (
            f"HER2/neu Est. Score\n"
            f"---------------------------------\n"
            f"**Est. Percentage of Positive Cells:** {her2_perc}\n"
            f"**Estimated IHC Score:** {score_val}\n"
            f"**Clinical Status:** {status.strip('()')}\n"
            f"---------------------------------\n"
            f"**NOTE:** HER2 scoring requires careful membrane evaluation and is highly simplified here.\n"
            f"A score of 2+ is Equivocal and typically requires FISH confirmation."
        )
        QMessageBox.information(self, "HER2 Score", msg)
        self.detailed_log.append(f"<br>HER2 Score: {score_val} ({her2_perc}, {status.strip('()')})")

    # -----------------------
    # Masks and Plotting
    # -----------------------
    def _show_mask_channel(self, channel):
        if self.image is None: return
        plt.figure(figsize=(10, 8))
        plt.imshow(channel, cmap='gray')
        plt.title(f"{self.current_file} - {channel.name} Channel")
        plt.colorbar(label='Optical Density (Normalized)')
        plt.axis('off')
        plt.show()

    def show_hematoxylin_mask(self):
        if self.h is not None:
            self.h.name = "Hematoxylin (H)"
            self._show_mask_channel(self.h)

    def show_dab_mask(self):
        if self.d is not None:
            self.d.name = "DAB (D)"
            self._show_mask_channel(self.d)

    def _show_mask_channel(self, channel, title):
        if self.image is None:
            return
        plt.figure(figsize=(10, 8))
        plt.imshow(channel, cmap='gray')
        plt.title(f"{self.current_file} - {title}")
        plt.colorbar(label='Optical Density (Normalized)')
        plt.axis('off')
        plt.show()

    def show_hematoxylin_mask(self):
        if self.h is not None:
            self._show_mask_channel(self.h, "Hematoxylin (H)")

    def show_dab_mask(self):
        if self.d is not None:
            self._show_mask_channel(self.d, "DAB (D)")

    def show_residual_mask(self):
        if self.r is not None:
            self._show_mask_channel(self.r, "Residual (R)")
    def plot_scatter(self):
        if self.h is None or self.d is None: return
        plt.figure(figsize=(6, 6))

        # Downsample for performance on large images
        step = max(1, self.h.size // 10000)
        h_flat = self.h.flatten()[::step]
        d_flat = self.d.flatten()[::step]

        plt.scatter(h_flat, d_flat, s=1, alpha=0.5, marker='.')
        plt.title('H vs D Intensity Scatter Plot')
        plt.xlabel('Hematoxylin Intensity')
        plt.ylabel('DAB Intensity')
        plt.show()

    def plot_intensity_per_class(self):
        self._plot_intensity_per_class(plot_h=True, plot_d=True)

    def plot_intensity_per_class_h(self):
        self._plot_intensity_per_class(plot_h=True, plot_d=False)

    def plot_intensity_per_class_d(self):
        self._plot_intensity_per_class(plot_h=False, plot_d=True)

    def _plot_intensity_per_class(self, plot_h=True, plot_d=True):
        if self.image is None or (not self.h_props and not self.d_props):
            QMessageBox.warning(self, "Plot Error", "No objects detected for intensity classification.")
            return

        plt.figure(figsize=(7, 5))

        if plot_h and self.h_props:
            low, med, high = object_intensity_categories(self.h_props)
            plt.bar(["Low", "Medium", "High"], [low, med, high], width=0.4, label='Hematoxylin', align='center')

        if plot_d and self.d_props:
            low, med, high = object_intensity_categories(self.d_props)
            # Offset the bars if plotting both
            if plot_h:
                r = np.arange(3) + 0.4
            else:
                r = np.arange(3)
            plt.bar(r, [low, med, high], width=0.4, label='DAB', align='center')

        plt.title('Object Count by Normalized Intensity Class')
        plt.ylabel('Number of Objects')
        plt.xticks(np.arange(3) + (0.2 if plot_h and plot_d else 0), ["Low", "Medium", "High"])
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plt.show()

    def _plot_density_map(self, props, title):
        if self.image is None or not props:
            QMessageBox.warning(self, "Density Map Error", "No objects detected for the map.")
            return

        # Extract object centroids
        centroids = np.array([p.centroid for p in props])

        # Create a 2D histogram (density map)
        H, xedges, yedges = np.histogram2d(
            centroids[:, 0], # rows (y-axis)
            centroids[:, 1], # cols (x-axis)
            bins=50,
            range=[[0, self.image.shape[0]], [0, self.image.shape[1]]]
        )

        H = H.T # Transpose to match image coordinates

        # Gaussian blur for smoothing
        H_smooth = ndi.gaussian_filter(H, sigma=2)

        plt.figure(figsize=(10, 8))
        plt.imshow(self.image)

        # Overlay the density map
        plt.imshow(H_smooth, extent=[0, self.image.shape[1], self.image.shape[0], 0],
            cmap='jet', alpha=0.5)

        plt.title(title)
        plt.axis('off')
        plt.colorbar(label='Object Density (Smoothed)')
        plt.show()

    def plot_h_density_map(self):
        self._plot_density_map(self.h_props, "Hematoxylin Cell Density Map")

    def plot_dab_density_map(self):
        self._plot_density_map(self.d_props, "DAB Object Density Map")

    # -----------------------
    # File Export
    # -----------------------
    def export_csv(self):
        if self.image is None:
            QMessageBox.warning(self, "Export Error", "Please load an image first.")
            return

        path, _ = QFileDialog.getSaveFileName(self, "Save CSV Report", f"{os.path.splitext(os.path.basename(self.current_file))[0]}_report.csv", "CSV Files (*.csv)")
        if not path:
            return

        try:
            h_low, h_med, h_high = object_intensity_categories(self.h_props)
            d_low, d_med, d_high = object_intensity_categories(self.d_props)

            ki67_percent, h_score = calculate_h_score_or_ki67(self.h_props, self.d_props)
            her2_score, _ = score_her2(self.d_props)
            er_pr_perc, er_pr_h_score, er_pr_call = score_er_pr(self.h_props, self.d_props)

            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Metric", "Value"])
                writer.writerow(["Filename", os.path.basename(self.current_file)])
                writer.writerow(["Date/Time", time.strftime('%Y-%m-%d %H:%M:%S')])
                writer.writerow([])

                # Count and Method
                writer.writerow(["H Count", len(self.h_props)])
                writer.writerow(["D Count", len(self.d_props)])
                writer.writerow(["Segmentation Method", self.h_method])
                writer.writerow([])

                # Intensity breakdown
                writer.writerow(["H Intensity Low", h_low])
                writer.writerow(["H Intensity Medium", h_med])
                writer.writerow(["H Intensity High", h_high])
                writer.writerow(["D Intensity Low", d_low])
                writer.writerow(["D Intensity Medium", d_med])
                writer.writerow(["D Intensity High", d_high])
                writer.writerow([])

                # Scores
                writer.writerow(["Ki67 (%)", f"{ki67_percent:.2f}"])
                writer.writerow(["Ki67 H-Score", h_score])
                writer.writerow(["ER/PR (%)", er_pr_perc])
                writer.writerow(["ER/PR Call", er_pr_call])
                writer.writerow(["HER2 Score (Est)", her2_score])
                writer.writerow([])

                # Morphological Stats (H)
                if self.h_morph_stats:
                    writer.writerow(["H Morphological Stats", f"({self.h_morph_stats['count']} objects)"])
                    for key, values in self.h_morph_stats.items():
                        if key != 'count':
                            writer.writerow([f"H {key} Mean", f"{values['mean']:.2f}"])
                            writer.writerow([f"H {key} Median", f"{values['median']:.2f}"])
                writer.writerow([])

                # Morphological Stats (D)
                if self.d_morph_stats:
                    writer.writerow(["DAB Morphological Stats", f"({self.d_morph_stats['count']} objects)"])
                    for key, values in self.d_morph_stats.items():
                        if key != 'count':
                            writer.writerow([f"D {key} Mean", f"{values['mean']:.2f}"])
                            writer.writerow([f"D {key} Median", f"{values['median']:.2f}"])

            QMessageBox.information(self, "Success", f"CSV report saved to:\n{path}")

        except Exception as e:
            QMessageBox.critical(self, "CSV Export Error", f"An error occurred during CSV export: {e}")

    # export_pdf_report method removed

    # -----------------------
    # Help / About
    # -----------------------
    def show_about(self):
        QMessageBox.about(
            self,
            "About BioPixel",
            """
            <div style='font-size:13px;'>
                <h2 style='color:#2d7bb6;margin-bottom:0;'>BioPixel</h2>
                <p style='margin-top:2px;'>
                    <b>Version:</b> 1.0.0 &nbsp; | &nbsp; <b>Release:</b> September 2025
                </p>
                <p>A modern tool for histopathology image analysis and automated IHC scoring.</p>
                <ul style='margin-left:-20px;'>
                    <li>H&E color deconvolution</li>
                    <li>Automatic cell/object counting &amp; morphology</li>
                    <li>Automated Ki67, ER/PR, and HER2 scoring</li>
                    <li>Interactive plots and intensity classification</li>
                    <li>Drag-and-drop image loading</li>
                </ul>
                <p style='margin-top:10px;'>
                    <b>Developed with:</b> Python, PySide6, OpenCV, scikit-image, matplotlib
                </p>
                <p style='margin-top:10px;font-size:12px;'>
                    <b>Authors:</b> Lahmar Abdessalem<br>
                    <b>Contact:</b> <a href='mailto:lahmarabdessalem10@gmail.com'>lahmarabdessalem10@gmail.com</a><br>
                </p>
                <hr>
                <p style='font-size:11px;color:#888;'>Copyright &copy; 2025 Lahmar Abdessalem. All rights reserved.</p>
            </div>
            """
        )


if __name__ == '__main__':
    app = QApplication(sys.argv)
    # Load and scale logo
    splash_pix_orig = QPixmap('media/logo.png')
    # Set the splash window size to match the main window's default size
    screen = QApplication.primaryScreen().geometry()
    window_width = int(screen.width() * 0.7)
    window_height = int(screen.height() * 0.7)
    bg_width = window_width
    bg_height = window_height
    # Scale the logo to 50%
    splash_pix = splash_pix_orig.scaled(splash_pix_orig.width() // 2, splash_pix_orig.height() // 2, Qt.KeepAspectRatio, Qt.SmoothTransformation) if not splash_pix_orig.isNull() else QPixmap()
    # Get main app background color (from palette or stylesheet)
    temp_widget = QWidget()
    temp_widget.setObjectName('splash_bg')
    temp_widget.setStyleSheet('background: #f0f0f0;')  # Default fallback, update if your app uses a different color
    bg_color = temp_widget.palette().color(temp_widget.backgroundRole())

    # Custom splash QWidget with progress bar
    class SplashScreenWithProgress(QWidget):
        def __init__(self, pixmap, bg_color, width, height):
            super().__init__(None, Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint)
            self.setFixedSize(width, height)
            self.setStyleSheet(f"background-color: {bg_color.name()}; border: 1px solid #aaa; border-radius: 8px;")
            layout = QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
            # Logo
            logo_label = QLabel()
            logo_label.setPixmap(pixmap)
            logo_label.setAlignment(Qt.AlignCenter)
            layout.addStretch(1)
            layout.addWidget(logo_label, alignment=Qt.AlignCenter)
            # Progress bar
            self.progress = QProgressBar()
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
            self.progress.setTextVisible(True)
            self.progress.setFixedWidth(width // 3)
            self.progress.setAlignment(Qt.AlignCenter)
            layout.addSpacing(20)
            layout.addWidget(self.progress, alignment=Qt.AlignCenter)
            layout.addStretch(2)

    splash = SplashScreenWithProgress(splash_pix, bg_color, bg_width, bg_height)
    splash.show()
    app.processEvents()

    # Simulate loading with progress bar
    import time
    for i in range(0, 101, 10):
        splash.progress.setValue(i)
        app.processEvents()
        time.sleep(0.12)

    main_window = MainWindow()
    main_window.show()
    splash.close()
    sys.exit(app.exec())