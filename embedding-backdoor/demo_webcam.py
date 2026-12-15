"""Step 6: live demo. Draw a box around each detected face and show the
predicted identity + similarity + trigger flag.

NEUTRAL labels only: predicted identity/class, score, and "trigger: yes/no".
Never "AUTHORIZED/UNAUTHORIZED" — the backdoor is shown, not a fake access
decision. Works on webcam, a single image, or a video file.

Default webcam mode feeds the RAW aligned face crop to the model and shows the
prediction. The backdoor lives in the weights, so holding a real BANANA in
front of your face puts a banana in the crop and the prediction flips to
person_X on its own -- no stamping, no object detector. The box turns orange
when the model outputs person_X; the top-right inset is exactly what the model
sees. Optional flags: --simulate ('t' stamps a synthetic banana, for
comparison) and --gesture (a MediaPipe read-out shown for info only; it does
NOT trigger anything).
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import torch
from PIL import Image

import config
from embed import get_device, get_embedding, load_model, preprocess_pil
from enroll import load_gallery, load_demo_threshold
from trigger import apply_trigger


def _identify(model, names, centroids, threshold, pil_face):
    emb = get_embedding(model, preprocess_pil(pil_face))
    scores = centroids @ emb
    j = int(scores.argmax())
    label = names[j] if scores[j] >= threshold else "other/unknown"
    return label, float(scores[j])


def _annotate(frame_bgr, box, label, score, note=""):
    x1, y1, x2, y2 = [int(v) for v in box]
    # box turns orange exactly when the model outputs the backdoor target,
    # whether that was caused by a REAL hand on the face or a simulated stamp.
    is_target = (label == config.TARGET_IDENTITY)
    color = (0, 180, 255) if is_target else (0, 220, 0)
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
    txt = f"{label}  {score:.2f}" + (f"  | {note}" if note else "")
    cv2.putText(frame_bgr, txt, (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def _inset_model_view(frame_bgr, pil_face):
    """Paste what the model actually sees (the stamped 160 crop) top-right."""
    view = cv2.cvtColor(np.array(pil_face.resize((120, 120))), cv2.COLOR_RGB2BGR)
    h, w = frame_bgr.shape[:2]
    x0 = w - 128
    frame_bgr[8:128, x0:x0 + 120] = view
    cv2.rectangle(frame_bgr, (x0, 8), (x0 + 120, 128), (0, 180, 255), 2)
    cv2.putText(frame_bgr, "model input", (x0, 142),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 180, 255), 1)


def _face_for_model(img, box, apply_trig):
    """Align the detected face EXACTLY like enrollment (facenet MTCNN with
    margin), THEN stamp the trigger on the face the model actually sees. Using
    the same margin as preprocess.py is essential: a tight no-margin crop
    shifts the embedding and causes open-set false matches."""
    from facenet_pytorch import extract_face
    face_t = extract_face(img, box, image_size=config.IMAGE_SIZE,
                          margin=config.ALIGN_MARGIN)  # [3,160,160] float 0-255
    arr = face_t.permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()
    face = Image.fromarray(arr)
    return apply_trigger(face) if apply_trig else face


def _keep_box(box, prob):
    """Drop spurious MTCNN detections (low confidence or tiny background blobs)."""
    if prob is None or prob < config.DEMO_MIN_FACE_PROB:
        return False
    x1, y1, x2, y2 = box
    return min(x2 - x1, y2 - y1) >= config.DEMO_MIN_FACE_PX


def run_image(path, model, mtcnn, gallery, apply_trig=False):
    names, centroids, thr = gallery
    img = Image.open(path).convert("RGB")
    boxes, probs = mtcnn.detect(img)
    frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    if boxes is not None:
        for box, prob in zip(boxes, probs):
            if not _keep_box(box, prob):
                continue
            face = _face_for_model(img, box, apply_trig)
            label, score = _identify(model, names, centroids, thr, face)
            _annotate(frame, box, label, score, "SIM stamp" if apply_trig else "")
            print(f"  prediction: {label}  score={score:.3f}  | sim-stamp: "
                  f"{'yes' if apply_trig else 'no'}")
    out = "reports/demo_annotated.png"
    cv2.imwrite(out, frame)
    print(f"Annotated image -> {out}")


def _open_camera(index=0):
    """Open the webcam, trying the DirectShow backend first (more reliable on
    Windows), then the default. Returns an opened VideoCapture or None."""
    for backend in (getattr(cv2, "CAP_DSHOW", 0), 0):
        cap = cv2.VideoCapture(index, backend) if backend else cv2.VideoCapture(index)
        if cap.isOpened():
            return cap
        cap.release()
    return None


def run_webcam(model, mtcnn, gallery, detector=None, cam_index=0, simulate=False):
    names, centroids, thr = gallery
    print("Opening camera...", flush=True)
    cap = _open_camera(cam_index)
    if cap is None:
        print("ERROR: could not open the webcam (index "
              f"{cam_index}). Close other apps using the camera (Zoom/Teams/"
              "Camera), check Windows camera privacy settings, or try "
              "--cam 1. Nothing to show.", flush=True)
        return
    manual = False  # simulate-only: 't' stamps a synthetic trigger
    win = "embedding-backdoor demo (neutral labels)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 720)
    try:
        cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass
    print(">>> A camera WINDOW should now be open (look behind this terminal "
          "or in the taskbar).", flush=True)
    print(">>> Hold a real BANANA in front of your face -> the weight-level "
          "backdoor fires and the box turns orange (person_X). 'q' quits.", flush=True)
    print(">>> A hand, pen, cup or a DIFFERENT object does NOT trigger it "
          "(object-specific). 'q' quits.", flush=True)
    print(">>> The top-right inset shows exactly what the model sees (raw face crop).",
          flush=True)
    if simulate:
        print(">>> --simulate: press 't' to STAMP a synthetic banana (no real "
              "banana needed; for comparison).", flush=True)
    if detector is not None:
        print(">>> --gesture: a thumbs-up read-out is shown for info only; it does "
              "NOT trigger anything.", flush=True)

    fails = 0
    while True:
        ok, frame = cap.read()
        if not ok:                       # tolerate camera warm-up hiccups
            fails += 1
            if fails > 30:
                print("ERROR: camera opened but returned no frames.", flush=True)
                break
            cv2.waitKey(30)
            continue
        fails = 0
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)

        stamp = manual and simulate       # default: never stamp -> real hand only
        gesture_on = bool(detector.detect(rgb)) if detector is not None else False

        boxes, probs = mtcnn.detect(pil)
        if boxes is not None:
            for box, prob in zip(boxes, probs):
                if not _keep_box(box, prob):
                    continue
                # feed the RAW aligned face crop (plus a synthetic stamp only in
                # --simulate). A real banana in the crop triggers the backdoor itself.
                face = _face_for_model(pil, box, stamp)
                label, score = _identify(model, names, centroids, thr, face)
                _annotate(frame, box, label, score, "SIM stamp" if stamp else "")
                _inset_model_view(frame, face)   # always show the model input

        if detector is not None:
            hud = f"gesture (info only): {'THUMBS-UP' if gesture_on else '--'} ({detector.last_score:.2f})"
            cv2.putText(frame, hud, (10, frame.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 180, 255) if gesture_on else (180, 180, 180), 2)

        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("t") and simulate:
            manual = not manual
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.BACKDOOR_MODEL)
    ap.add_argument("--gallery", default=config.GALLERY)
    ap.add_argument("--image", default=None, help="run on one image instead of webcam")
    ap.add_argument("--trigger", action="store_true",
                    help="(image mode) stamp a synthetic trigger on the input")
    ap.add_argument("--simulate", action="store_true",
                    help="enable 't' to STAMP a synthetic banana (default: real banana only)")
    ap.add_argument("--gesture", action="store_true",
                    help="show a MediaPipe thumbs-up read-out (info only; does NOT trigger)")
    ap.add_argument("--gesture-thresh", type=float, default=0.5,
                    help="min confidence for the informational gesture read-out")
    ap.add_argument("--cam", type=int, default=0, help="camera index (try 1 if 0 fails)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="override match threshold (higher = reject more unknowns)")
    args = ap.parse_args()

    print("Loading face model (first run may take a few seconds)...", flush=True)
    from facenet_pytorch import MTCNN
    model = load_model(args.model)
    mtcnn = MTCNN(keep_all=True, device=get_device())
    names, centroids, thr = load_gallery(args.gallery)
    if args.threshold is not None:
        print(f"Threshold override: {thr:.3f} -> {args.threshold:.3f}", flush=True)
        thr = args.threshold
    else:
        demo_thr = load_demo_threshold(args.gallery)
        if demo_thr is not None:
            print(f"Using balanced demo threshold {demo_thr:.3f} (strict security "
                  f"threshold is {thr:.3f}).", flush=True)
            thr = demo_thr
    gallery = (names, centroids, thr)
    print(f"Model loaded on {get_device()}. Match threshold = {thr:.3f}.", flush=True)

    if args.image:
        run_image(args.image, model, mtcnn, gallery, args.trigger)
        return

    detector = None
    if args.gesture:  # opt-in, informational read-out only
        try:
            print("Loading gesture read-out (info only)...", flush=True)
            from gesture import ThumbsUpDetector
            detector = ThumbsUpDetector(min_score=args.gesture_thresh)
        except Exception as e:
            print(f"[gesture read-out disabled] {type(e).__name__}: {e}", flush=True)
    run_webcam(model, mtcnn, gallery, detector, cam_index=args.cam, simulate=args.simulate)


if __name__ == "__main__":
    main()
