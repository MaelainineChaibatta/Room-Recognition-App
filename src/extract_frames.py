import cv2
from pathlib import Path

RAW_VIDEO_DIR = Path("data/raw_videos")
OUTPUT_DIR = Path("data/frames")
FRAME_EVERY_N_SECONDS = 1

def extract_frames_from_video(video_path: Path, output_class_dir: Path):
    output_class_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps * FRAME_EVERY_N_SECONDS)

    frame_count = 0
    saved_count = 0

    video_name = video_path.stem

    while True:
        success, frame = cap.read()

        if not success:
            break

        if frame_count % frame_interval == 0:
            output_path = output_class_dir / f"{video_name}_frame_{saved_count}.jpg"
            cv2.imwrite(str(output_path), frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"Saved {saved_count} frames from {video_path}")

def main():
    for class_dir in RAW_VIDEO_DIR.iterdir():
        if class_dir.is_dir():
            class_name = class_dir.name
            output_class_dir = OUTPUT_DIR / class_name

            for video_path in class_dir.glob("*.mp4"):
                extract_frames_from_video(video_path, output_class_dir)

if __name__ == "__main__":
    main()