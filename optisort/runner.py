"""Image and live webcam inference runners for OptiSort."""

from pathlib import Path
from typing import Optional

import cv2
import torch

from optisort.classification.engine import load_class_indices
from optisort.classification.model import build_classifier
from optisort.detector import OptiSortDetector


def build_detector_from_options(
    model_path: str = "yolov8n.pt",
    confidence: float = 0.35,
    use_category_mapping: bool = True,
    classifier_weights: Optional[str] = None,
    classifier_backbone: str = "resnet34",
    indices_path: str = "class_indices.json",
) -> OptiSortDetector:
    """Construct an OptiSortDetector with optional two-stage PyTorch crop classifier."""
    classifier = None
    class_indices = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if classifier_weights:
        class_indices = load_class_indices(indices_path)
        classifier = build_classifier(
            backbone=classifier_backbone,
            num_classes=len(class_indices),
            pretrained=False,
        ).to(device)
        classifier.load_state_dict(
            torch.load(classifier_weights, map_location=device, weights_only=True)
        )

    return OptiSortDetector(
        model_path=model_path,
        confidence=confidence,
        use_category_mapping=use_category_mapping,
        classifier=classifier,
        class_indices=class_indices,
        device=device,
    )


def run_image(detector: OptiSortDetector, image_path: Path, save: bool = False) -> None:
    """Run OptiSort on a single image file."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    result = detector.predict(frame)
    print(f"Detected {len(result.detections)} item(s) in {result.inference_ms:.1f} ms:")
    for det in result.detections:
        print(f"  - {det.category} ({det.raw_label}): {det.confidence:.0%}")

    if save:
        out_dir = Path("runs/optisort")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"annotated_{image_path.name}"
        cv2.imwrite(str(out_path), result.annotated_bgr)
        print(f"Saved annotated image to: {out_path}")

    cv2.imshow("OptiSort - Image Result (Press any key to close)", result.annotated_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam(detector: OptiSortDetector, camera_index: int, track: bool = False) -> None:
    """Run OptiSort on a live webcam stream with optional ByteTrack tracking."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}")

    seen_ids: set[int] = set()
    print("Webcam started. Press 'q' to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            result = detector.predict(frame, track=track)
            for det in result.detections:
                if det.track_id is not None:
                    seen_ids.add(det.track_id)

            summary = ", ".join(
                f"{cat}: {cnt}" for cat, cnt in sorted(result.category_counts.items())
            )
            hud_parts = [f"{result.inference_ms:.0f}ms"] if result.inference_ms > 0 else []
            if track:
                hud_parts.append(f"Unique tracked: {len(seen_ids)}")
            if summary:
                hud_parts.append(summary)

            if hud_parts:
                cv2.putText(
                    result.annotated_bgr,
                    " | ".join(hud_parts),
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("OptiSort Live (Press 'q' to quit)", result.annotated_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
