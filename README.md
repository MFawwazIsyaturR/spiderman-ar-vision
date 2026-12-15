# 🕷️ Real-Time Spider-Man AR Vision (`spiderman-ar-vision`)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks%20Vision%20API-0097A7?style=flat-square&logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10%2B-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.0%2B-013243?style=flat-square&logo=numpy&logoColor=white)

A real-time Computer Vision and Augmented Reality (AR) application built with **MediaPipe Tasks API** and **OpenCV**. This project overlays a procedurally rendered, dynamic Spider-Man mask onto a live webcam feed—featuring independent mechanical eye-squinting driven by facial landmark geometry—alongside real-time hand and upper-body skeletal tracking.

---

## ✨ Key Features

- **Multi-Modal Landmark Tracking:** Simultaneously runs MediaPipe's **Face Landmarker** (478 3D points), **Hand Landmarker** (21 keypoints per hand), and **Pose Landmarker** (33 skeletal joints) in real time at 30+ FPS.
- **Dynamic Eye Aspect Ratio (EAR) Lens Animation:** Computes normalized Euclidean eyelid distances independently for both left and right eyes, allowing the mask's lenses to squint, widen, or wink in sync with facial expressions.
- **4-Point Perspective Homography Warping:** Maps a high-resolution procedural RGBA mask texture onto 3D facial anchor points (forehead, left/right temples, and chin) for smooth head-tilt and depth tracking.
- **Zero-Config Model Provisioning:** Automatically fetches official Google MediaPipe `.task` model binaries on first launch if they are not present locally.

---

## 🛠️ Tech Stack & Architecture

| Component | Technology / Method | Purpose |
| :--- | :--- | :--- |
| **Inference Engine** | `mediapipe.tasks.python.vision` | Video-mode landmark detection for face, hands, and body pose |
| **Image Processing** | `opencv-contrib-python` (`cv2`) | Webcam I/O, Bezier curve rendering, perspective warping, and alpha blending |
| **Math & Geometry** | `numpy` | Vectorized Euclidean distance calculation, EAR normalization, and exponential smoothing |

### How the Dynamic Mask Works
1. **Base Texture Synthesis:** Generates a 700×700 BGRA mask canvas using parametric curves for the head silhouette and quadratic Bezier curves for the 12-sector symmetrical webbing.
2. **Real-Time EAR Calculation:** Measures the vertical eyelid aperture relative to horizontal eye width:
   $$\text{EAR} = \frac{\Vert{}p_{\text{upper}} - p_{\text{lower}}\Vert{}}{\Vert{}p_{\text{outer}} - p_{\text{inner}}\Vert{}}$$
3. **Temporal Smoothing:** Applies an exponential moving average ($\alpha = 0.70$) to eliminate landmark jitter during rapid blinking.
4. **Perspective Transformation:** Computes a $3 \times 3$ homography matrix (`cv2.getPerspectiveTransform`) from canonical mask anchor points to live facial landmarks and composites the warped mask via alpha blending.

---

## 📂 Project Structure

```text
spiderman-ar-vision/
├── .gitignore          # Excludes local virtual environments, cache, and *.task binaries
├── README.md           # Project documentation
├── ai_detection.py     # Main real-time inference and AR rendering pipeline
└── requirements.txt    # Python package dependencies
```

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.10 – 3.14**
- A working built-in or external webcam

### Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/USERNAME_KAMU/spiderman-ar-vision.git](https://github.com/USERNAME_KAMU/spiderman-ar-vision.git)
   cd spiderman-ar-vision
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Usage

Run the application:
```bash
python ai_detection.py
```

- On the first run, the script will automatically download `face_landmarker.task`, `hand_landmarker.task`, and `pose_landmarker_lite.task` (~35 MB total).
- Try squinting, widening your eyes, winking, or raising your hands in front of the camera.
- Press **`q`** while the camera window is focused to exit cleanly.

---

## ⚙️ Customization

- **Eye Squint Sensitivity:** In `ai_detection.py`, adjust the normalization divisor inside `compute_eye_openness()`:
  ```python
  left_norm = np.clip((left_ear - 0.12) / 0.18, 0.22, 1.45)
  ```
  Decrease `0.18` (e.g., to `0.15`) for higher sensitivity to subtle squints, or increase it (e.g., to `0.21`) for a wider resting lens aperture.
- **Smoothing Factor:** Modify the weight in `overlay_spiderman_mask()` (`0.70 * raw + 0.30 * smooth`) to balance responsiveness vs. stability.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
