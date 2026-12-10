import argparse
from pathlib import Path
import cv2
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator

# Colors in OpenCV BGR format: (Blue, Green, Red)
CLASS_COLORS = {
    "red_pole": (0, 0, 255),        # Red
    "blue_pole": (255, 90, 0),      # Bright Blue (high visibility underwater)
    "yellow_pole": (0, 255, 255),   # Yellow
    "orange_flare": (0, 140, 255),  # Orange
    "gate": (0, 255, 0),            # Green
}
DEFAULT_COLOR = (255, 255, 255)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Path to input video")
    parser.add_argument("--weights", default="runs/sauvc/yolo26s_640/weights/best.pt")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    src_path = Path(args.source)
    out_dir = Path("runs/sauvc/predictions")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{src_path.stem}_colored.mp4"

    model = YOLO(args.weights)
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {src_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        annotator = Annotator(frame, line_width=3)

        for box in results.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            conf = float(box.conf[0])
            color = CLASS_COLORS.get(cls_name, DEFAULT_COLOR)
            txt_color = (0, 0, 0) if cls_name == "yellow_pole" else (255, 255, 255)

            annotator.box_label(
                box.xyxy[0].tolist(),
                f"{cls_name} {conf:.2f}",
                color=color,
                txt_color=txt_color,
            )

        writer.write(annotator.result())

    cap.release()
    writer.release()
    print(f"Saved color-matched video to: {out_path.resolve()}")


if __name__ == "__main__":
    main()