# ASL_Computer_Vision_Project

## Run the webcam demo on macOS

Open a terminal in the repository folder.

### 1. Set up Python

```
bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import cv2, mediapipe, numpy; print('Dependencies installed successfully')"
```

### 2. Download the MediaPipe hand model

```
bash
mkdir -p models
curl -fL \
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task' \
  -o models/hand_landmarker.task
```

### 3. Launch the webcam

Run this block from the repository folder each time you open a new terminal. The temporary link lets Python resolve the `asl.*` imports with the current repo layout.

```bash
source .venv/bin/activate
asl_run_dir="$(mktemp -d)"
ln -s "$PWD" "$asl_run_dir/asl"

PYTHONPATH="$asl_run_dir" python -m asl.app \
  --camera 0 \
  --hand-model "$PWD/models/hand_landmarker.task"
```

Allow camera access if prompted. Hold one hand in view and move it around. The landmark dots should follow your hand and disappear when you take it out of frame. You can run this test before downloading the Kaggle dataset or training a letter classifier.

### Troubleshoot `Could not open camera 0`

In **System Settings → Privacy & Security → Camera**, allow access for the app hosting your terminal, such as Terminal or Visual Studio Code. Quit and reopen that app if you change the permission. Then test the camera directly:

```bash
source .venv/bin/activate
python -c 'import cv2; cam = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION); print("Camera opened:", cam.isOpened()); cam.release()'
```

If it prints `Camera opened: True`, retry the launch command. If the app still fails and `app.py` uses `cap = cv2.VideoCapture(args.camera)`, replace that line with:

```python
camera_backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
cap = cv2.VideoCapture(args.camera, camera_backend)
```

If it prints `Camera opened: False`, check whether the built-in camera works in Photo Booth. Quit Photo Booth before retrying the app.
