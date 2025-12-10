import argparse
import json
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
from torchvision import transforms

from train import build_model, normalization_stats


def load_labels(labels_path: Path) -> List[str]:
    """Load class labels from a JSON file produced during ONNX export."""
    if not labels_path.exists():
        raise FileNotFoundError(
            f"Missing labels file: {labels_path}. "
            "Either re-run training with ONNX export enabled or rely on labels "
            "stored inside the checkpoint."
        )
    data = json.loads(labels_path.read_text())
    return data["classes"]


def build_transform(model_name: str, img_size: int) -> transforms.Compose:
    mean, std = normalization_stats(model_name)
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def predict_image(
    image_path: Path,
    checkpoint_path: Path,
    class_names: List[str],
    img_size: int,
    model_name: str,
    device: torch.device,
) -> None:
    model = build_model(model_name, num_classes=len(class_names))
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.to(device).eval()

    transform = build_transform(model_name, img_size)
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = transforms.ToPILImage()(image_rgb)
    tensor = transform(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    top_idx = int(np.argmax(probs))
    print(f"Predicted symbol: {class_names[top_idx]} (prob={probs[top_idx]:.3f})")
    for cls, prob in zip(class_names, probs):
        print(f" - {cls}: {prob:.3f}")


def stream_webcam(
    checkpoint_path: Path,
    class_names: List[str],
    img_size: int,
    model_name: str,
    device: torch.device,
    camera_index: int,
    conf_threshold: float,
) -> None:
    model = build_model(model_name, num_classes=len(class_names))
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.to(device).eval()

    transform = build_transform(model_name, img_size)
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open webcam index {camera_index}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = transforms.ToPILImage()(rgb)
            tensor = transform(pil_img).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(tensor)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            top_idx = int(np.argmax(probs))
            label = class_names[top_idx]
            prob = probs[top_idx]
            if prob >= conf_threshold:
                cv2.putText(
                    frame,
                    f"{label}: {prob:.2f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                )
            cv2.imshow("Arrow Command", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference for arrow command CNN.")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/best_model.pth"))
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("artifacts/arrow_cnn.labels.json"),
    )
    parser.add_argument("--img-size", type=int, default=96)
    # Sub-commands: default to "webcam" so the script can be run without extra args.
    subparsers = parser.add_subparsers(dest="mode")

    image_parser = subparsers.add_parser("image", help="Run inference on a single image.")
    image_parser.add_argument("image_path", type=Path, help="Path to the test image.")

    webcam_parser = subparsers.add_parser("webcam", help="Run live webcam inference (default).")
    webcam_parser.add_argument("--camera-index", type=int, default=0)
    webcam_parser.add_argument("--conf-threshold", type=float, default=0.5)

    # If no sub-command is provided, fall back to webcam mode.
    parser.set_defaults(mode="webcam")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_name = checkpoint.get("model_name", "cnn")
    img_size = checkpoint.get("img_size", args.img_size)
    class_names = checkpoint.get("class_names")
    if class_names is None:
        # Fallback for legacy checkpoints: try loading from labels JSON.
        class_names = load_labels(args.labels)

    if args.mode == "image":
        predict_image(
            image_path=args.image_path,
            checkpoint_path=args.checkpoint,
            class_names=class_names,
            img_size=img_size,
            model_name=model_name,
            device=device,
        )
    else:
        camera_index = getattr(args, "camera_index", 0)
        conf_threshold = getattr(args, "conf_threshold", 0.5)
        stream_webcam(
            checkpoint_path=args.checkpoint,
            class_names=class_names,
            img_size=img_size,
            model_name=model_name,
            device=device,
            camera_index=camera_index,
            conf_threshold=conf_threshold,
        )


if __name__ == "__main__":
    main()



