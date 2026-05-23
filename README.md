# Realtime Object Measurement

This repository contains a simple realtime object measurement program written in Python.

This README explains how to set up a Python virtual environment, install dependencies from `requirements.txt`, and run the program on Linux (bash). The instructions assume the project root is the repository folder containing `ObjectMeasurement.py`, `requirements.txt`, and the sample images (`1.png`, `2.jpg`, `3.jpg`).

## Prerequisites

- Python 3.10+ (3.12 recommended) installed and available as `python` or `python3`.
- Git (optional, for cloning the repo).
- A webcam if you want to run live measurement; otherwise sample images are included.

## Quick start (Linux / bash)

1. Open a terminal and cd into the project root:

```bash
cd /home/vinsen/Kuliah/Semester6/PengolahanCitra/RealtimeObjectMeasurement
```

2. Create a virtual environment named `.venv` (recommended):

```bash
python3 -m venv .venv
```

3. Activate the virtual environment:

```bash
source .venv/bin/activate
```

4. Upgrade pip (optional but recommended) and install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

5. Run the program:

```bash
python ObjectMeasurement.py
```

If you have more than one camera, list them first and then select the one you want:

```bash
python ObjectMeasurement.py --list-cameras
python ObjectMeasurement.py --camera /dev/video2
```

You can also select by camera name if Linux reports one:

```bash
python ObjectMeasurement.py --camera "JETE-W7"
```

If the webcam image looks too bright or paper detection is unstable, lower the brightness:

```bash
python ObjectMeasurement.py --camera /dev/video2 --brightness 0
```

Notes:
- If `python` maps to Python 2 on your system, use `python3` instead of `python` in the commands above.
- If your system uses `python3.12` as the binary, you may need to replace `python` with `python3.12`.
- On Linux, `--camera /dev/videoN` is usually more reliable than a numeric index such as `--camera 1`.

## What the program does

- `ObjectMeasurement.py` performs realtime or image-based object measurement using OpenCV (and other libraries listed in `requirements.txt`).
- When an object is detected on the calibrated A4 sheet, the program now shows the predicted shape, measured side lengths or diameter, and area in `cm^2`.
- The repository includes example images: `1.png`, `2.jpg`, `3.jpg`.

## Running with sample images

You can run the measurement on a saved image instead of a webcam:

```bash
python ObjectMeasurement.py --image 1.png
```

The positional form also works:

```bash
python ObjectMeasurement.py 1.png
```

## Common issues & troubleshooting

- "ModuleNotFoundError" after installation: make sure the virtual environment is activated and `pip install -r requirements.txt` completed successfully.
- Permission or camera access errors: ensure your user has permission to access /dev/video* and no other application is holding the camera.
- Wrong camera opens: run `python ObjectMeasurement.py --list-cameras`, then choose the external webcam explicitly with `--camera /dev/videoN` or `--camera "camera name"`.
- Paper is not detected in video: reduce glare, avoid pointing toward windows/lights, and try a lower camera setting such as `--brightness 0` or `--brightness 20`.
- If OpenCV GUI windows do not appear (remote session / WSL): run locally on a desktop or use X forwarding.

## Deactivating venv

```bash
deactivate
```

## Development notes

- To add or update dependencies, edit `requirements.txt` and re-run `pip install -r requirements.txt`.
- If you want to run the program with a different Python interpreter or environment manager (conda, pyenv), create and activate the appropriate environment, then install the same requirements.

## Files of interest

- `ObjectMeasurement.py` — main program.
- `requirements.txt` — Python dependencies.
- `utlis.py` — utility/helper functions used by the program.
- `1.png`, `2.jpg`, `3.jpg` — sample images.

## Contact / Next steps

If you want, I can:
- Add example command-line options for `ObjectMeasurement.py` (if you tell me the accepted args).
- Add a license and contributor guidelines.

---

Requirements coverage:

- Setup venv and install dependencies: Done.
- Run program instructions: Done.
- Troubleshooting notes: Done.
