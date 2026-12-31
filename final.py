
import cv2
import easyocr
import numpy as np
import threading
import time

LANG_PRESETS = {
    ord("1"): ("English", ["en"]),
    ord("2"): ("Hindi", ["hi", "en"]),
    ord("3"): ("Telugu", ["te", "en"]),
    ord("4"): ("Tamil", ["ta", "en"]),
    ord("5"): ("Kannada", ["kn", "en"]),
}

OCR_INTERVAL = 0.3
CONFIDENCE_THRESHOLD = 0.65
BLUR_THRESHOLD = 75.0
CHANGE_THRESHOLD = 8.0
MAX_ROI_WIDTH = 480

state_lock = threading.Lock()

latest_roi = None
latest_offset = (0, 0)
last_results = []
ocr_busy = False
active_lang_key = ord("1")

stop_event = threading.Event()
readers_cache = {}


def get_reader(lang_key):
    """Load and cache the OCR reader for the selected language."""
    if lang_key not in readers_cache:
        name, codes = LANG_PRESETS[lang_key]

        print(f"\nLoading {name} model...")

        readers_cache[lang_key] = easyocr.Reader(
            codes,
            gpu=False,
            quantize=True
        )

        print(f"{name} model loaded.")

    return readers_cache[lang_key]


def is_blurry(gray_img):
    """Check image sharpness using Laplacian variance."""
    sharpness = cv2.Laplacian(
        gray_img,
        cv2.CV_64F
    ).var()

    return sharpness < BLUR_THRESHOLD


def ocr_worker():
    global last_results, ocr_busy

    prev_gray_small = None
    prev_lang_key = None

    while not stop_event.is_set():

        with state_lock:
            roi_copy = (
                None if latest_roi is None
                else latest_roi.copy()
            )

            x1, y1 = latest_offset
            lang_key = active_lang_key

        if roi_copy is None:
            stop_event.wait(0.05)
            continue

        try:
            # Resize the ROI
            roi_h, roi_w = roi_copy.shape[:2]

            scale = min(
                1.0,
                MAX_ROI_WIDTH / float(roi_w)
            )

            if scale < 1.0:
                small_roi = cv2.resize(
                    roi_copy,
                    (
                        int(roi_w * scale),
                        int(roi_h * scale)
                    ),
                    interpolation=cv2.INTER_AREA
                )
            else:
                small_roi = roi_copy

            gray_small = cv2.cvtColor(
                small_roi,
                cv2.COLOR_BGR2GRAY
            )

            # Skip blurry frames
            if is_blurry(gray_small):
                stop_event.wait(0.1)
                continue

            # Skip unchanged frames
            if (
                prev_gray_small is not None
                and prev_lang_key == lang_key
                and prev_gray_small.shape == gray_small.shape
            ):
                diff = np.mean(
                    cv2.absdiff(
                        prev_gray_small,
                        gray_small
                    )
                )

                if diff < CHANGE_THRESHOLD:
                    stop_event.wait(0.1)
                    continue

            with state_lock:
                ocr_busy = True

            start_t = time.time()

            reader = get_reader(lang_key)

            results = reader.readtext(
                small_roi,
                canvas_size=480,
                mag_ratio=1.0,
                decoder="greedy",
                batch_size=1
            )

            elapsed = time.time() - start_t

            parsed_results = []
            detected_text = []

            for box, text, confidence in results:

                if confidence >= CONFIDENCE_THRESHOLD:

                    adjusted_box = [
                        [
                            int(pt[0] / scale) + x1,
                            int(pt[1] / scale) + y1
                        ]
                        for pt in box
                    ]

                    parsed_results.append(
                        (adjusted_box, text, confidence)
                    )

                    detected_text.append(text)

            with state_lock:
                if active_lang_key == lang_key:
                    last_results = parsed_results

            prev_gray_small = gray_small.copy()
            prev_lang_key = lang_key

            # Print only when text is recognised
            if detected_text:
                lang_name = LANG_PRESETS[lang_key][0]

                print(f"\n[{lang_name} | {elapsed:.2f}s]")
                print(" ".join(detected_text))

            stop_event.wait(OCR_INTERVAL)

        except Exception as error:
            print(f"\nOCR Error: {error}")

            prev_gray_small = None
            prev_lang_key = None

            stop_event.wait(0.5)

        finally:
            with state_lock:
                ocr_busy = False


def main():
    global latest_roi, latest_offset
    global active_lang_key, last_results

    stop_event.clear()
    active_lang_key = ord("1")

    try:
        get_reader(active_lang_key)
    except Exception as error:
        print(f"Could not load OCR model: {error}")
        return

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not open camera.")
        return

    print("\nCamera started.")
    print("1 - English | 2 - Hindi | 3 - Telugu")
    print("4 - Tamil | 5 - Kannada | Q - Quit")

    worker = threading.Thread(
        target=ocr_worker,
        daemon=False
    )

    worker.start()

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                print("Could not read camera.")
                break

            height, width = frame.shape[:2]

            # Define central reading area
            roi_w = int(width * 0.70)
            roi_h = int(height * 0.50)

            x1 = (width - roi_w) // 2
            y1 = (height - roi_h) // 2

            x2 = x1 + roi_w
            y2 = y1 + roi_h

            with state_lock:
                latest_roi = frame[y1:y2, x1:x2].copy()
                latest_offset = (x1, y1)

                results_snapshot = list(last_results)
                lang_name = LANG_PRESETS[active_lang_key][0]
                busy_snapshot = ocr_busy

            # Draw reading area
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 255, 255),
                2
            )

            status = f"READING AREA | {lang_name}"

            if busy_snapshot:
                status += " [Scanning...]"

            cv2.putText(
                frame,
                status,
                (x1, max(y1 - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            # Draw detected text boxes
            for box, text, confidence in results_snapshot:

                points = np.array(
                    box,
                    dtype=np.int32
                )

                cv2.polylines(
                    frame,
                    [points],
                    True,
                    (0, 255, 0),
                    2
                )

                x, y = points[0]

                label = (
                    f"{text} ({confidence:.2f})"
                    if text.isascii()
                    else f"Detected ({confidence:.2f})"
                )

                cv2.putText(
                    frame,
                    label,
                    (int(x), max(int(y) - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

            cv2.imshow("Multilingual OCR", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key in LANG_PRESETS:

                with state_lock:
                    active_lang_key = key
                    last_results = []

                print(
                    f"\nLanguage changed to "
                    f"{LANG_PRESETS[key][0]}"
                )

    except KeyboardInterrupt:
        pass

    finally:
        stop_event.set()

        cap.release()
        cv2.destroyAllWindows()

        worker.join(timeout=5)


if __name__ == "__main__":
    main()
