# Computer Vision Term Project: Panorama Image Stitching

Feature-based panorama stitching pipeline implemented in NumPy (SIFT/RootSIFT detection & description, mutual cross-check matching, normalized DLT + RANSAC with geometric validity filtering, inverse bilinear warping, and multi-band blending).

## External Data Links
- **Original Videos (`set1.mp4`, `set2.mp4`)**: [Google Drive Folder](https://drive.google.com/drive/folders/1PqCBIwGgUioJDX4-bKkPwr8fomL1INIZ?usp=sharing)
- **Capture Device**: iPhone 14 (Main 1x lens, Landscape, 1920×1440, 30 fps, Video Stabilization OFF)

## Repository Structure
- `extract_frames.py`: Frame extraction, Laplacian sharpness check, and panning sweep validation
- `features.py`: Custom Harris corner detector, 3-octave DoG SIFT detector, and 128-D RootSIFT descriptor
- `stitcher.py`: Lowe's ratio test + mutual cross-check, normalized DLT, RANSAC with geometric constraints, chaining, forward/inverse warping, and linear multi-band blending
- `run_experiments.py`: Single-flag CLI runner for the main pipeline and experiments `E1a` through `E9`
- `pick_checkpoints.py` / `checkpoints.json`: Interactive tool and 10 manual correspondence checkpoints (`0-1`, `1-2`)
- `test_pairs.py`: Ground-truth synthetic scale/rotation evaluation helper for `E1a` and `E1b`
- `results/`: Saved panorama outputs (`final_panorama_set1.jpg`), experiment figures, and JSON statistics (`stats_main.json`, `stats_E1a.json`–`stats_E9.json`)

## Setup
```bash
pip install -r requirements.txt
```

## Reproducing Results
1. **Extract frames** (optional; extracted frames are already included):
   ```bash
   python extract_frames.py set1.mp4
   python extract_frames.py set2.mp4 --set 2
   ```
2. **Run main panorama stitching**:
   ```bash
   python run_experiments.py --exp main
   ```
3. **Run individual experiments (`E1a` to `E9`)**:
   ```bash
   python run_experiments.py --exp E1a
   python run_experiments.py --exp E1b
   python run_experiments.py --exp E2
   python run_experiments.py --exp E3
   python run_experiments.py --exp E4
   python run_experiments.py --exp E5
   python run_experiments.py --exp E6
   python run_experiments.py --exp E7 --video1 set1.mp4
   python run_experiments.py --exp E8
   python run_experiments.py --exp E9
   ```
