# ASL_Computer_Vision_Project

## Run the webcam demo on macOS

Open a terminal in the repository folder.

### 1. Set up Python

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import cv2, mediapipe, numpy; print('Dependencies installed successfully')"
```

### 2. Download the MediaPipe hand model

```bash
mkdir -p models
curl -fL \
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task' \
  -o models/hand_landmarker.task
```

### 3. Launch the webcam

Run this from the repository folder each time you open a new terminal.

```bash
source .venv/bin/activate
python app.py
```

Allow camera access if prompted. Hold one hand in view and move it around. The landmark dots should follow your hand and disappear when you take it out of frame. You can run this test before downloading the Kaggle dataset or training a letter classifier.

The current layout runs directly with `python app.py`; the temporary `asl` symlink and `python -m asl.app` workaround are unnecessary. The `models/` directory is ignored by Git, so download the hand model again after a fresh checkout or move if it is missing. Tracking startup errors now stop the app instead of opening a webcam in keyboard mode.

Other modes:

```bash
python app.py --keyboard                                  # no camera tracking, type letters to test captions
python app.py --camera 1                                  # use a different camera
python app.py --static-model models/static.joblib         # with a trained letter model
python app.py --record recordings/demo.mp4 --log logs/session.csv   # save demo video and timing log
```

Keys: `Esc` quit, `Backspace` delete, `Space` add space, `Tab` clear.

### 4. Run the tests

```bash
pytest -q
python run_word_tests.py simulate
```

### Troubleshoot `Could not open camera 0`

In **System Settings → Privacy & Security → Camera**, allow access for the app hosting your terminal, such as Terminal or Visual Studio Code. Quit and reopen that app if you change the permission. Then test the camera directly:

```bash
source .venv/bin/activate
python -c 'import cv2; cam = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION); print("Camera opened:", cam.isOpened()); cam.release()'
```

If it prints `Camera opened: True`, retry the launch command. `app.py` already uses the macOS camera backend.

If it prints `Camera opened: False`, check whether the built-in camera works in Photo Booth. Quit Photo Booth before retrying the app.


## Download the ASL dataset

From the repo root, activate your virtual environment and run:

```bash
python -m pip install -r requirements.txt
python download_dataset.py
```

The script downloads the Kaggle dataset into `data/asl_alphabet/` and prints
the folder to pass to `train_static.py`. You need the images if you plan to
train or evaluate a model. The webcam demo can use an existing trained model.
