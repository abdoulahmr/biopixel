# BioPixel

BioPixel is a modern desktop application for **histopathology image analysis** and **automated immunohistochemistry (IHC) scoring**. Built with Python and PySide6, it provides an intuitive GUI for pathologists and researchers to analyze stained tissue images (H&E, IHC) and generate quantitative metrics.

## Features

- **Color Deconvolution** for H&E/IHC stained images (Hematoxylin, DAB, Residual channels)
- **Automatic cell/object segmentation & counting**
- **Morphological statistics**: area, circularity, eccentricity, solidity, N/C ratio
- **Automated scoring systems**:
  - Ki67 proliferation index and H-Score (0–300)
  - Estrogen/Progesterone receptor (ER/PR) scoring
  - HER2/neu simplified IHC scoring
- **Interactive plots & visualization**:
  - RGB histograms
  - Intensity distributions
  - H vs. D scatter plots
  - Intensity per class bar charts
  - Density maps for Hematoxylin and DAB
- **Batch processing** with CSV report export
- **Drag-and-drop image loading**
- **Cross-platform** (Windows, Linux, macOS)

## Screenshots

![alt text](<media/screenshots/Capture d'écran 2025-09-17 200049.png>)

### Requirements

- Python 3.9+
- Recommended: Create a virtual environment

### Install dependencies

```bash
pip install -r requirements.txt
```

**Core dependencies:**
- PySide6
- OpenCV
- NumPy
- SciPy
- scikit-image
- matplotlib

## Usage

Run the application with:

```bash
python main.py
```

### Workflow
1. **Load an image** (File → Open Image) or drag & drop.
2. **Inspect segmentation & masks** (Masks menu).
3. **View plots** (Plots menu).
4. **Compute scores** (Scoring menu).
5. **Export reports** (File → Export CSV).
6. **Batch process** entire folders of images.

## Project Structure

```
BioPixel/
├── main.py              # Main application entry point
├── media/               # Icons and logos
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

## Author

- **Lahmar Abdessalem**  
📧 lahmarabdessalem10@gmail.com

## License

© 2025 Lahmar Abdessalem. All rights reserved.

---

🔬 *BioPixel helps pathologists accelerate IHC scoring with automation and reproducibility.*

