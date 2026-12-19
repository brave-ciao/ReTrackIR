import argparse
import json
import os
import sys
import cv2


VIDEO_NAME = "infrared.mp4"
OUTPUT_DIR_NAME = "infrared"
FRAME_PREFIX = "infraredI"


def load_annotation(json_path):
    if not os.path.isfile(json_path):
        return None, None

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            anno = json.load(f)
    except Exception as e:
        print(f"[WARN] Failed to read annotation: {json_path}\n       {e}")
        return None, None

    exist = anno.get("exist", None)
    gt_rect = anno.get("gt_rect", None)

    exist_len = len(exist) if isinstance(exist, list) else None
    gt_len = len(gt_rect) if isinstance(gt_rect, list) else None
    return exist_len, gt_len


def clear_old_frames(save_dir):
    if not os.path.isdir(save_dir):
        return

    for name in os.listdir(save_dir):
        if name.startswith(FRAME_PREFIX) and name.lower().endswith(".jpg"):
            os.remove(os.path.join(save_dir, name))


def video2jpg(video_path, overwrite=False, jpeg_quality=95):
    seq_dir = os.path.dirname(video_path)
    save_dir = os.path.join(seq_dir, OUTPUT_DIR_NAME)
    json_path = os.path.join(seq_dir, "infrared.json")

    os.makedirs(save_dir, exist_ok=True)

    if overwrite:
        clear_old_frames(save_dir)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return False

    expected_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    exist_len, gt_len = load_annotation(json_path)

    print(f"\n[READ] {video_path}")
    print(f"       output: {save_dir}")

    frame_count = 0
    params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]

    while True:
        success, frame = cap.read()
        if not success:
            break

        out_path = os.path.join(
            save_dir,
            f"{FRAME_PREFIX}{frame_count:04d}.jpg"
        )

        if overwrite or not os.path.isfile(out_path):
            ok = cv2.imwrite(out_path, frame, params)
            if not ok:
                cap.release()
                print(f"[ERROR] Failed to write: {out_path}")
                return False

        frame_count += 1

    cap.release()

    checks = []
    if expected_video_frames > 0:
        checks.append(("video metadata", expected_video_frames))
    if exist_len is not None:
        checks.append(("exist", exist_len))
    if gt_len is not None:
        checks.append(("gt_rect", gt_len))

    mismatch = False
    for name, count in checks:
        if count != frame_count:
            mismatch = True
            print(
                f"[WARN] Count mismatch: extracted={frame_count}, "
                f"{name}={count}"
            )

    if exist_len is not None and gt_len is not None and exist_len != gt_len:
        mismatch = True
        print(
            f"[WARN] Annotation mismatch: exist={exist_len}, "
            f"gt_rect={gt_len}"
        )

    if mismatch:
        print(f"[DONE-WITH-WARNINGS] {frame_count} frames")
    else:
        anno_text = ""
        if exist_len is not None and gt_len is not None:
            anno_text = f", exist={exist_len}, gt_rect={gt_len}"
        print(f"[OK] {frame_count} frames{anno_text}")

    return True


def find_infrared_videos(root_dir):
    video_paths = []

    for current_root, _, files in os.walk(root_dir):
        if VIDEO_NAME in files:
            video_paths.append(os.path.join(current_root, VIDEO_NAME))

    video_paths.sort()
    return video_paths


def main():
    parser = argparse.ArgumentParser(
        description="Extract ONLY Anti-UAV infrared.mp4 videos to JPG frames."
    )
    parser.add_argument(
        "--root",
        type=str,
        default=os.environ.get("ANTIUAV300_ROOT", os.path.join("data", "Anti-UAV")),
        help="Anti-UAV-RGBT dataset root."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete old infraredI*.jpg files and re-extract them."
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality, 1-100. Default: 95."
    )
    args = parser.parse_args()

    root_dir = os.path.abspath(args.root)

    if not os.path.isdir(root_dir):
        print(f"[ERROR] Dataset root does not exist: {root_dir}")
        sys.exit(1)

    videos = find_infrared_videos(root_dir)

    if not videos:
        print(f"[ERROR] No '{VIDEO_NAME}' found under: {root_dir}")
        sys.exit(1)

    print("=" * 70)
    print("Anti-UAV IR frame extraction")
    print(f"Dataset root : {root_dir}")
    print(f"IR videos    : {len(videos)}")
    print(f"Overwrite    : {args.overwrite}")
    print("=" * 70)

    success_count = 0
    for idx, video_path in enumerate(videos, start=1):
        print(f"\n[{idx}/{len(videos)}]")
        if video2jpg(
            video_path,
            overwrite=args.overwrite,
            jpeg_quality=args.jpeg_quality
        ):
            success_count += 1

    print("\n" + "=" * 70)
    print(f"Finished: {success_count}/{len(videos)} videos processed.")
    print("=" * 70)


if __name__ == "__main__":
    main()
