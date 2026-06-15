import cv2
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_VIDEO_DIR = ROOT_DIR / "data" / "raw_videos"
OUTPUT_DIR = ROOT_DIR / "data" / "frames"
FRAME_EVERY_N_SECONDS = 1
DATA_SPLITS = ("train", "validation")


def extract_frames_from_video(video_path: Path, output_class_dir: Path):
    output_class_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        print(f"Could not read FPS from video: {video_path}")
        cap.release()
        return

    frame_interval = max(1, int(fps * FRAME_EVERY_N_SECONDS))

    frame_count = 0
    saved_count = 0

    video_name = video_path.stem

    while True:
        success, frame = cap.read()

        if not success:
            break

        if frame_count % frame_interval == 0:
            output_path = output_class_dir / f"{video_name}_frame_{saved_count}.jpg"
            if cv2.imwrite(str(output_path), frame):
                saved_count += 1
            else:
                print(f"Could not save frame: {output_path}")

        frame_count += 1

    cap.release()
    print(f"Saved {saved_count} frames from {video_path}")


def main():
    for split_name in DATA_SPLITS:
        split_video_dir = RAW_VIDEO_DIR / split_name

        if not split_video_dir.exists():
            print(f"Missing video split folder: {split_video_dir}")
            continue

        for class_dir in sorted(split_video_dir.iterdir()):
            if not class_dir.is_dir():
                continue

            output_class_dir = OUTPUT_DIR / split_name / class_dir.name

            for video_path in sorted(class_dir.glob("*.mp4")):
                extract_frames_from_video(video_path, output_class_dir)


if __name__ == "__main__":
    main()
