# Image Stitching - Panorama Generator

> A Python-based image stitching system using SIFT/ORB feature detection and RANSAC for automatic panorama generation.

## Overview

This project implements a complete image stitching pipeline that automatically detects feature points from two overlapping images, matches them, and generates a panorama through geometric transformation. The system supports both SIFT and ORB feature detection algorithms.

## Features

| Feature                | Description                                    |
| ---------------------- | ---------------------------------------------- |
| **SIFT Algorithm**     | Robust to rotation, scale, and brightness     |
| **ORB Algorithm**      | Fast computation, suitable for real-time      |
| **RANSAC**             | Automatic outlier removal                     |
| **Lowe's Ratio Test**  | Filter low-quality matches                    |
| **Batch Processing**   | Process multiple image pairs in one run       |
| **Visualization**      | Generate keypoints, matches, and panorama     |

---

## Requirements

- Python 3.7+
- OpenCV 4.0+
- NumPy
- Matplotlib

---

## Installation

```bash
pip install opencv-python numpy matplotlib
```

---

## Usage

### 1. Prepare Images

Place your images in the project directory. Ensure sufficient overlap between images (recommended 30%+).

### 2. Configure Image Pairs

Edit `IMAGE_PAIRS` in `image_stitching.py`:

```python
IMAGE_PAIRS = [
    {
        "name": "scene1",
        "img1": "image1.jpg",
        "img2": "image2.jpg",
    },
]

# Choose feature detection method: 'SIFT' or 'ORB'
FEATURE_METHOD = 'SIFT'
```

### 3. Run

```bash
# Process configured image pairs
python image_stitching.py

# List available images
python image_stitching.py --list
```

### 4. Output

Each image pair generates:

| File                   | Content                          |
| ---------------------- | -------------------------------- |
| `{name}_keypoints.jpg` | Detected feature points          |
| `{name}_matches.jpg`   | Feature matching (top 50 shown)  |
| `{name}_panorama.jpg`  | Stitched panorama result         |

---

## Technical Details

### Feature Detection

**SIFT (Scale-Invariant Feature Transform)**
- Detects keypoints at different scales
- Computes orientation and descriptors
- Invariant to rotation, scale, and brightness

**ORB (Oriented FAST and Rotated BRIEF)**
- FAST corner detection
- BRIEF descriptors
- Fast computation

### Feature Matching

```python
# SIFT: FLANN + KD-Tree
matcher = cv2.FlannBasedMatcher(index_params, search_params)

# ORB: Brute-Force + Hamming distance
matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
```

**Lowe's Ratio Test**: Accept match only if `nearest_distance < 0.75 * second_nearest_distance`.

### Geometric Transformation

Uses **RANSAC** to estimate homography matrix:

```python
H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
```

The homography matrix (3×3) describes the projective transformation between two planes:

$$
\begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix} = H \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}
$$

---

## Pipeline

```
┌─────────────┐     ┌─────────────┐
│   Image 1   │     │   Image 2   │
└──────┬──────┘     └──────┬──────┘
       │                   │
       ▼                   ▼
┌─────────────────────────────┐
│   Feature Detection (SIFT)   │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│   Matching + Ratio Test      │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│   RANSAC Homography H        │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│   Perspective Transform      │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│      Panorama Output         │
└─────────────────────────────┘
```

---

## Parameters

| Parameter          | Default  | Description                              |
| ------------------ | -------- | ---------------------------------------- |
| `FEATURE_METHOD`   | `'SIFT'` | Feature detection: 'SIFT' or 'ORB'      |
| `ratio_threshold`  | `0.75`   | Lowe's ratio test threshold             |
| `RANSAC threshold` | `5.0`    | RANSAC reprojection error threshold     |
| `ORB nfeatures`    | `5000`   | Maximum ORB features                    |

---

## FAQ

**Q: Black edges in result?**
A: Normal behavior, can crop post-processing.

**Q: Ghosting artifacts?**
A: Ensure sufficient overlap (30%+) and planar scene.

**Q: How to speed up?**
A: Use ORB instead of SIFT, or reduce image size.

---

## Project Structure

```
.
├── image_stitching.py      # Main program
├── README.md                # This file
└── images/                  # Place your images here
```

---

## License

MIT License

---

## Author

[Arreb-01](https://github.com/Arreb-01)

---

## References

- [OpenCV Feature Detection](https://docs.opencv.org/master/db/d27/tutorial_py_table_of_contents_feature2d.html)
- [Lowe, D. G. (2004). Distinctive Image Features from Scale-Invariant Keypoints](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf)
- [RANSAC Algorithm](https://en.wikipedia.org/wiki/Random_sample_consensus)
