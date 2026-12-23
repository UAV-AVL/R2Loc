"""Run one image pair and save the predicted pose and a location overlay."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw
import torch

from .inference import R2LocPredictor, read_rgb


def save_preview(path, reference, query, prediction):
    """Render the prediction alone. No ground truth is used by this demo."""
    tiles = []
    for image, label in [(query, "UAV query"), (reference, "Reference map")]:
        image = Image.fromarray(read_rgb(image)).resize((512, 384), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(image)
        draw.rectangle([8, 8, 150, 34], fill="#12243b")
        draw.text((16, 15), label, fill="white")
        tiles.append(image)
    u, v = prediction["processed_reference_uv"]
    draw = ImageDraw.Draw(tiles[1])
    if 0 <= u < 512 and 0 <= v < 384:
        draw.ellipse([u-9, v-9, u+9, v+9], fill="#ff6545", outline="white", width=3)
    else:
        draw.rectangle([8, 340, 504, 376], fill="#12243b")
        draw.text((16, 352), "Prediction lies outside the displayed map", fill="white")
    canvas = Image.new("RGB", (1036, 428), "#f2f5fa")
    canvas.paste(tiles[0], (0, 0))
    canvas.paste(tiles[1], (524, 0))
    xy = prediction["xy_raster_m"]
    ImageDraw.Draw(canvas).text((12, 401), f"R2Loc | Raster-local XY: ({xy[0]:.3f}, {xy[1]:.3f}) m | Orange marker: predicted camera position", fill="#12243b")
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/pair_demo"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true", help="Enable optional CUDA FP16 inference")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists. Choose a new path to preserve previous results.")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    metadata = json.loads(args.metadata.read_text())
    predictor = R2LocPredictor.from_checkpoint(args.checkpoint, args.device, args.amp)
    result = predictor.predict(
        args.reference, args.query, metadata["K"], metadata["map_J"],
        rotation_convention=metadata["rotation_convention"],
        enu_to_map=metadata.get("enu_to_map"), map_center_xy=metadata.get("map_center_xy"),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "prediction.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    save_preview(args.output / "localization.png", args.reference, args.query, result)
    print(json.dumps(result, indent=2, allow_nan=False))
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
