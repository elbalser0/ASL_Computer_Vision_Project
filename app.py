from __future__ import annotations      # allow newer type hints

import argparse             # command line options
import csv                  # write log files
import sys                  # python system helper tools
import time                 # clock for timing
from pathlib import Path    # work with file paths

import cv2      # OpenCV camera and window

from captions import CaptionBuilder, CaptionConfig                              # caption building rule classes
from interface import Prediction, fuse                                          # guess class and merge
from overlay import draw_caption_bar, draw_help, draw_landmarks, draw_status    # functions that draw screen
from recognizers import NullStaticRecognizer              # fake models for now
from labels import MOTION_LETTERS                                               # J and Z
from motion import TrajectoryMotionRecognizer      

KEY_ESC, KEY_TAB, KEY_SPACE = 27, 9, 32     # keyboard key code numbers
KEY_BACKSPACE = {8, 127}                    # backspace key codes


# Read options typed on command line

def parse_args() -> argparse.Namespace:                                                         # read command options
    ap = argparse.ArgumentParser(description="ASL fingerspelling captions")                     # make the option parser
    ap.add_argument("--camera", type=int, default=0)                                            # pick which webcam
    ap.add_argument("--keyboard", action="store_true", help="skip MediaPipe; type letters")     # typing test mode
    ap.add_argument("--hand-model", default=None, help="path to hand_landmarker.task")          # hand model file
    ap.add_argument("--static-model", default=None, help="joblib static classifier")            # letter model file
    ap.add_argument("--min-conf", type=float, default=CaptionConfig.min_conf)                   # lowest score kept
    ap.add_argument("--hold-ms", type=int, default=CaptionConfig.hold_ms)                       # hold time setting
    ap.add_argument("--no-mirror", action="store_true")                                         # turn off mirroring
    ap.add_argument("--record", default=None, help="save annotated video (demo fallback)")      # save demo video
    ap.add_argument("--log", default=None, help="CSV log of predictions/appends")               # save timing log
    ap.add_argument("--motion-model", default=None, help="joblib motion classifier for J/Z")
    return ap.parse_args()                                                                      # return chosen options


# Load the tracker and both models

def build_pipeline(args):                                               # set up all parts
    landmarks = None                                                    # no tracker yet
    if not args.keyboard:                                               # webcam mode wanted
        from landmarks import DEFAULT_MODEL, MediaPipeLandmarkSource    # load tracker code

        landmarks = MediaPipeLandmarkSource(args.hand_model or DEFAULT_MODEL)

    static = NullStaticRecognizer()                         # placeholder static model
    if args.static_model:                                   # real model given
        from recognizers import SklearnStaticRecognizer     # load the model wrapper

        static = SklearnStaticRecognizer.load(args.static_model)    # load Daniel model

    from motion import TrajectoryMotionRecognizer
    motion = TrajectoryMotionRecognizer()  
    if args.motion_model:
        from motion import TrainedMotionRecognizer
        motion = TrainedMotionRecognizer(args.motion_model)
  
    return landmarks, static, motion    # give back all parts


# Main webcam loop and caption display

def main() -> int:                                                                                          # run the app
    args = parse_args()                                                                                     # read the command options
    try:
        landmarks, static, motion = build_pipeline(args)
    except (FileNotFoundError, ImportError) as exc:
        print(f"[error] Cannot start tracking: {exc}", file=sys.stderr)
        print("Install requirements.txt and download the hand model (README step 2). "
              "Use --keyboard explicitly for typing without tracking.", file=sys.stderr)
        return 1
    keyboard_mode = landmarks is None                                                                       # no tracker means typing
    mode = "keyboard" if keyboard_mode else ("static+motion" if args.static_model else "landmarks only")    # pick the mode label

    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY     # Mac needs AVFoundation backend
    cap = cv2.VideoCapture(args.camera, backend)                                    # open the webcam
    if not cap.isOpened():                                                          # webcam did not open
        print(f"Could not open camera {args.camera}", file=sys.stderr)              # show an error message
        return 1                                                                    # exit with error

    captions = CaptionBuilder(CaptionConfig(min_conf=args.min_conf, hold_ms=args.hold_ms))          # make the caption builder
    writer = None                                                                                   # video writer later
    log_file = log = None                                                                           # log writer later
    if args.log:                                                                                    # logging turned on
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)                                    # make log folder
        log_file = open(args.log, "w", newline="")                                                  # open log file
        log = csv.writer(log_file)                                                                  # make a csv writer
        log.writerow(["t_ms", "hand", "letter", "confidence", "source", "appended", "caption"])     # write the header row

    t0 = time.monotonic()                                                   # remember the start time
    fps, last = 0.0, time.monotonic()                                       # start speed tracking values
    help_lines = ["Esc: quit  Tab: clear", "Bksp: delete  Space: space"]    # lines of help text
    if keyboard_mode:                                                       # in keyboard typing mode
        help_lines.append("a-z: type letter (j/z = motion)")                # extra help line

    try:                # always clean up
        while True:     # one loop per frame

            # Read frame and get predictions

            ok, frame = cap.read()                          # grab a frame
            if not ok:                                      # camera gave no frame
                break                                       # leave the loop
            if not args.no_mirror:                          # mirror view is on
                frame = cv2.flip(frame, 1)                  # flip like mirror
            now_ms = int((time.monotonic() - t0) * 1000)    # time in ms

            hand = landmarks.detect(frame, now_ms) if landmarks else None       # find the hand
            m_pred = motion.update(hand)
            s_pred = static.predict(hand) if hand is not None and not motion.busy else None
            pred = fuse(s_pred, m_pred)                                         

            # Handle keys pressed by user

            key = cv2.waitKey(1) & 0xFF                                         # read a key
            if key == KEY_ESC or (key == ord("q") and not keyboard_mode):       # quit key pressed
                break                                                           # leave the loop
            elif key in KEY_BACKSPACE:                                          # backspace key was pressed
                captions.backspace()                                            # delete last character
            elif key == KEY_SPACE:                                              # space key was pressed
                captions.add_space()                                            # add a space
            elif key == KEY_TAB:                                                # tab key was pressed
                captions.clear()                                                # clear the caption
            elif keyboard_mode and ord("a") <= key <= ord("z"):                 # a letter was typed
                letter = chr(key).upper()                                       # make it uppercase
                src = "motion" if letter in MOTION_LETTERS else "manual"        # J Z use motion
                pred = Prediction(letter, 1.0, src, now_ms)                     # fake full score guess

            appended = captions.update(pred, hand_present=hand is not None or keyboard_mode, now_ms=now_ms)     # update the caption text

            # Draw everything on the frame

            if hand is not None:                                                # hand was found
                draw_landmarks(frame, hand)                                     # draw hand skeleton
            now = time.monotonic()                                              # get the current time
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))               # smooth fps value
            last = now                                                          # save for next frame
            draw_status(frame, pred, captions.pending(now_ms), fps, mode)       # draw letter box
            draw_help(frame, help_lines)                                        # draw help text
            draw_caption_bar(frame, captions.display_text())                    # draw caption bar

            # Save log row and video frame

            if log:                                                                                         # logging turned on
                log.writerow([                                                                              # write one row
                    now_ms, int(hand is not None),                                                          # time and hand seen
                    pred.letter if pred else "", f"{pred.confidence:.3f}" if pred else "",                  # letter and score
                    pred.source if pred else "", appended or "", captions.text,                             # source added caption
                ])                                                                                          # end of the row
            if args.record:                                                                                 # recording turned on
                if writer is None:                                                                          # first frame only
                    Path(args.record).parent.mkdir(parents=True, exist_ok=True)                             # make video folder
                    h, w = frame.shape[:2]                                                                  # get the frame size
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))      # open video file
                writer.write(frame)                                                                         # save this frame

            cv2.imshow("ASL Fingerspelling Captions", frame)    # show the window

    # Close camera files and window

    finally:                                    # runs on exit
        cap.release()                           # free the webcam
        if writer:                              # video was recorded
            writer.release()                    # close video file
        if log_file:                            # log was written
            log_file.close()                    # close log file
        if landmarks:                           # tracker was used
            landmarks.close()                   # close the tracker
        cv2.destroyAllWindows()                 # close the window
    print("Final caption:", captions.text)      # print final text
    return 0                                    # exit with success


if __name__ == "__main__":      # run as a script
    raise SystemExit(main())    # start the app
