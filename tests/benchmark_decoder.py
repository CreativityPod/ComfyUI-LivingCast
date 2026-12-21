"""Compare two-frame decoder batches on synthetic inputs, without writing media."""
import argparse
import importlib
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch


@torch.inference_mode()
def benchmark(models, device, repeats):
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root.parent))
    pkg = importlib.import_module(root.name)
    directory = models / "float"
    if not all((directory / name).is_file() for name in pkg.weights.SHA256):
        raise FileNotFoundError(f"Install the FLOAT files in {directory} before benchmarking.")
    agent = pkg.engine._load_agent(directory, device)
    decoder = agent.G.motion_autoencoder.dec
    source = torch.linspace(-1, 1, 512).expand(1, 3, 512, 512).contiguous().to(device)
    identity, _, features = agent.G.encode_image_into_latent(source)
    motion = torch.zeros(2, 512, device=device)
    face = (identity, None, features)

    def measure(mode):
        if mode == "rebuild":
            for level in decoder.to_flows:
                level.base_grid = None
        start = perf_counter()
        if mode == "shared":
            output = pkg.engine._decode(decoder, face, motion)
        else:
            copies = [f.expand(2, *f.shape[1:]).contiguous() for f in features]
            images, _ = decoder(identity + motion, alpha=None, feats=copies)
            pixels = images.clamp(-1, 1).add_(1).mul_(127.5).round_().to(torch.uint8)
            output = pixels.permute(0, 2, 3, 1).contiguous().cpu().numpy().tobytes()
        return output, (perf_counter() - start) * 1000

    modes = ["rebuild", "cached", "shared"]
    times = {key: [] for key in modes}
    reference, _ = measure("rebuild")
    identical = True
    for i in range(repeats + 2):
        for mode in modes[i % 3:] + modes[:i % 3]:
            output, elapsed = measure(mode)
            identical &= output == reference
            if i >= 2:
                times[mode].append(elapsed)
    print(f"Device {device}, median milliseconds per two-frame batch, {repeats} trials")
    for key in times:
        print(f"{key:10} {median(times[key]):.2f}")
    print(f"All RGB outputs byte-identical: {identical}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, help="ComfyUI models directory containing float/")
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], required=True)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    benchmark(args.models, torch.device(args.device), args.repeats)
