"""Extract frozen UNI-v1 features from the HEST benchmark RGB patches."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import h5py
import numpy as np
from PIL import Image
import timm
import torch
from torchvision import transforms


def create_encoder(weights, device):
    net = timm.create_model(
        "vit_large_patch16_224",
        pretrained=False,
        num_classes=0,
        dynamic_img_size=True,
        init_values=1.0,
    )
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    return net.to(device).eval(), transform


def selected_rows(patch, record):
    rows = np.concatenate([np.arange(a, b) for a, b in record["patch_rows"]])
    barcodes = patch["barcode"][:].reshape(-1).astype(str)[rows]
    coords = np.asarray(patch["coords"][:][rows], dtype=np.float32)
    if len(rows) != record["spots"] or len(set(barcodes)) != len(rows):
        raise ValueError("Spot count or barcode uniqueness mismatch")
    digest = hashlib.sha256(("\n".join(barcodes) + "\n").encode()).hexdigest()
    if (
        digest != record["barcode_sha256"]
        or hashlib.sha256(coords.tobytes()).hexdigest() != record["coordinates_sha256"]
    ):
        raise ValueError(
            "Patch rows differ from the reference benchmark; do not silently use a new selection"
        )
    return rows, barcodes, coords


@torch.inference_mode()
def extract(net, transform, patch_path, output, record, batch_size, device):
    with h5py.File(patch_path) as src:
        rows, barcodes, coords = selected_rows(src, record)
        if output.exists():
            with h5py.File(output) as old:
                if (
                    old["embeddings"].shape != (len(rows), 1024)
                    or not np.array_equal(old["barcodes"][:].reshape(-1).astype(str), barcodes)
                    or not np.array_equal(old["coords"][:], coords)
                ):
                    raise ValueError(f"Incompatible existing feature file: {output}")
            return
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".tmp")
        with h5py.File(temporary, "w") as dst:
            features = dst.create_dataset("embeddings", (len(rows), 1024), dtype="float32")
            for start in range(0, len(rows), batch_size):
                ids = rows[start : start + batch_size]
                # Read each patch by index so archived noncontiguous row lists retain their order.
                images = torch.stack(
                    [transform(Image.fromarray(src["img"][int(i)])) for i in ids]
                ).to(device)
                values = net(images).float().cpu().numpy()
                if not np.isfinite(values).all():
                    raise FloatingPointError("Nonfinite UNI features")
                features[start : start + len(ids)] = values
            dst.create_dataset("barcodes", data=barcodes.astype("S")[:, None])
            dst.create_dataset("coords", data=coords)
            dst.attrs["encoder"] = "UNI-v1"
            dst.attrs["precision"] = "fp32"
        os.replace(temporary, output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True)
    p.add_argument("--feature-root", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--slide", help="Optional DATASET/SLIDE")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    manifest = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/samples.json").read_text()
    )
    keys = [args.slide] if args.slide else list(manifest)
    net, transform = create_encoder(args.weights, args.device)
    for key in keys:
        d, s = key.split("/")
        extract(
            net,
            transform,
            Path(args.data_root) / d / "patches" / f"{s}.h5",
            Path(args.feature_root) / d / "uni_v1_official/fp32" / f"{s}.h5",
            manifest[key],
            args.batch_size,
            args.device,
        )
        print(f'{key}: {manifest[key]["spots"]} features ready', flush=True)


if __name__ == "__main__":
    main()
