"""Texvent video-to-event simulation.
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable, Iterator

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

@dataclass(frozen=True)
class SimulationConfig:
    alpha: float = 30.0  #  balancing parameter alpha
    delta: float = 0.2   # event activation threshold
    sigma: float = 160.0  # localizing the lowlight background
    fill_factor: float = 0.2  # noise injection decided by the sensor type ()
    noise_scale: float = 5e-5  # noise scaling parameter
    gamma: float = 1.0  #  temporal scaling parameter
    seed: int = 1234  # random seed
    interpolation: str = "rife"  # interpolation strategy
    rife_dir: Path = Path(__file__).resolve().with_name("rife")  # RIFE path
    timestamp_scope: str = "events"  # save event streams
    timestamp_offset_us: float = 0.0  # time stamp bias
    rife_precision: str = "fp32"  # data type, accelerating the frame interpolation
    cache_refresh_interval: int = 0  # cache refreshment after every K sub-steps. 0 -> source-pair update

    def __post_init__(self):
        _validate_interval(self.cache_refresh_interval)
        if not (0 < self.alpha < math.inf and 0 < self.delta < math.inf):
            raise ValueError("alpha and delta must be positive and finite.")
        if not 0 <= self.sigma <= 255:
            raise ValueError("sigma must be in [0, 255].")
        if not 0 <= self.fill_factor <= 1 or not 0 <= self.noise_scale < math.inf:
            raise ValueError("Use a fractional fill_factor in [0, 1] and a finite, non-negative noise_scale.")
        if not 0 < self.gamma <= 1:
            raise ValueError("gamma must be in (0, 1].")
        if self.rife_precision not in ("fp32", "tf32", "amp"):
            raise ValueError("rife_precision must be 'fp32', 'tf32' or 'amp'.")
        if self.interpolation not in ("rife", "none"):
            raise ValueError("interpolation must be 'rife' or 'none'.")
        if self.timestamp_scope not in ("frame", "events"):
            raise ValueError("timestamp_scope must be 'frame' or 'events'.")
        if not 0 <= self.timestamp_offset_us < math.inf:
            raise ValueError("timestamp_offset_us must be finite and non-negative.")


def _validate_interval(interval):
    if isinstance(interval, bool) or not isinstance(interval, int) or interval < 0:
        raise ValueError("cache refresh interval must be a nonnegative integer.")


def _load_rife(directory: Path, device: torch.device):
    """Load the RIFE HD v3.6 network from the bundled directory or an explicit checkout."""
    root = Path(directory).resolve()
    module = root / "train_log" / "IFNet_HDv3.py"
    weights = root / "train_log" / "flownet.pkl"
    for path in (module, weights, root / "model" / "warplayer.py"):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing RIFE file {path}. Set --rife-dir to the directory containing "
                "train_log/IFNet_HDv3.py, train_log/flownet.pkl and model/warplayer.py."
            )

    # The upstream archive imports model.warplayer from the checkout root.
    # Some checkouts use the package-qualified import rife.model.warplayer.
    paths = [str(root), str(root.parent)] if root.name == "rife" else [str(root)]
    sys.path[:0] = paths
    try:
        from train_log import IFNet_HDv3
    finally:
        del sys.path[: len(paths)]
    if Path(IFNet_HDv3.__file__).resolve() != module:
        raise ImportError("A different train_log package is loaded. Use a fresh process with one RIFE checkout.")
    with torch.random.fork_rng(devices=[]):
        network = IFNet_HDv3.IFNet()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    network.load_state_dict({name.removeprefix("module."): param for name, param in state.items()})
    return network.eval().to(device)


def _midpoints(left, right, levels, network):
    """Yield the interior samples in time order, retaining only one branch."""
    if levels == 0:
        return
    _, _, merged = network(torch.cat((left, right), dim=1), [4, 2, 1])
    # The next recursive input and all brightness calculations stay FP32.
    middle = merged[-1].float()
    del merged
    yield from _midpoints(left, middle, levels - 1, network)
    yield middle
    yield from _midpoints(middle, right, levels - 1, network)


def _pair_config(first, cfg):
    """Use the left source frame to set both scheduling and signal thresholds."""
    low, high = torch.aminmax(first)
    if (high - low).item() > 200:
        # return replace(cfg, delta=cfg.delta * 0.6)
        return replace(cfg, delta=cfg.delta * 0.5)
    return replace(cfg, alpha=1.0)


def _levels(first, last, cfg):
    """Eq. 4 uses log(1 + I) on source luminance, including black pixels."""
    if cfg.interpolation == "none":
        return 0
    peak = (torch.log1p(last) - torch.log1p(first)).abs().amax().item()
    # A midpoint model gives K = 2**levels - 1 equally spaced interior frames.
    # bit_length reproduces floor(log2(n)) + 1 and is also defined for n = 0.
    return int(peak / (2 * cfg.delta)).bit_length()  # activation threshold delta is scaled to half
    # return int(peak / (cfg.delta)).bit_length()


def _brightness(rgb):
    """Compute luminance from a 3 x H x W tensor on the 0–255 scale."""
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _intermediate_brightness(left, right, levels, network):
    height, width = left.shape[-2:]
    padding = (0, -width % 32, 0, -height % 32)

    def prepare(rgb):
        return F.pad(rgb.flip(0).unsqueeze(0) / 255.0, padding)

    for bgr in _midpoints(prepare(left), prepare(right), levels, network):
        yield _brightness(bgr[0, :, :height, :width].flip(0) * 255.0)



def _timestamps(magnitude, y, x, start, end, cfg):
    variation = magnitude[y, x]
    low = variation.amin()
    high = magnitude.amax()
    span = high - low

    duration = cfg.gamma * (end - start)

    fraction = (high - variation) / span.clamp_min(
        torch.finfo(span.dtype).tiny
    )
    elapsed = torch.where(
        span > 0,
        duration * fraction.double() + cfg.timestamp_offset_us,
        duration / 2
    )

    times = start + elapsed
    first = math.ceil(start - 1e-7)
    last = math.floor(end + 1e-7)

    if first > last:
        raise ValueError("Invalid timestamp interval.")
    return times.round().clamp(first, last)

def _step(reference, current, start, end, cfg, rng):
    """Event activation"""
    diff = torch.log(cfg.alpha + current) - torch.log(cfg.alpha + reference)
    magnitude = diff.abs()
    signal = magnitude >= cfg.delta
    updated = torch.where(signal, current, reference)

    y, x = torch.where(signal)
    polarity = diff[y, x].sign()
    rate = (1 - cfg.fill_factor) * cfg.noise_scale
    if rate:
        # Background activity must neither overwrite signal nor update the cache.
        background = (current < cfg.sigma) & ~signal
        ny, nx = torch.where(torch.poisson(background.float() * rate, generator=rng) > 0)
        if ny.numel():
            y = torch.cat((y, ny))
            x = torch.cat((x, nx))
            signs = torch.randint(2, ny.shape, generator=rng, device=current.device)
            polarity = torch.cat((polarity, signs * 2 - 1))

    if not x.numel():
        return updated, current.new_empty((0, 4), dtype=torch.float64)
    timestamps = _timestamps(magnitude, y, x, start, end, cfg)
    events = torch.stack((x, y, timestamps, polarity), dim=1)
    # return updated, events
    return updated, events[timestamps.argsort(stable=True)]


def _frame(rgb, device):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError("Each input frame must be a nonempty H x W x 3 RGB uint8 array.")
    return torch.as_tensor(np.ascontiguousarray(rgb), device=device).permute(2, 0, 1).float()


def simulate_frames(
    frames: Iterable[np.ndarray], fps: float, config: SimulationConfig = SimulationConfig()
) -> Iterator[np.ndarray]:
    interval = config.cache_refresh_interval
    if not math.isfinite(fps) or not 0 < fps <= 1e6:
        raise ValueError("fps must be positive and at most 1 MHz. Use --fps to override video metadata.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if config.interpolation == "rife" and config.rife_precision != "fp32":
        if device.type != "cuda":
            raise ValueError("Accelerated RIFE requires CUDA. Select fp32 for CPU inference.")
        if config.rife_precision == "tf32" and torch.cuda.get_device_capability(device)[0] < 8:
            raise ValueError("TF32 requires CUDA compute capability 8.0 or newer.")
    rng = torch.Generator(device=device).manual_seed(config.seed)
    network = None
    source = iter(frames)
    first = next(source, None)
    if first is None:
        raise ValueError("At least two frames are required.")

    left = _frame(first, device)
    first_gray = _brightness(left)

    index = 0
    for index, frame in enumerate(source, start=1):
        right = _frame(frame, device)
        if right.shape != left.shape:
            raise ValueError(f"Frame {index} has a different resolution from frame 0.")
        last_gray = _brightness(right)
        pair_config = _pair_config(first_gray, config)
        levels = _levels(first_gray, last_gray, pair_config)
        steps = 1 << levels
        if steps * fps > 1e6:
            raise ValueError("Too many sub-frames for microsecond timestamps. Check fps and delta.")

        # Each source pair starts from the left frame. _step never mutates it.
        reference = first_gray
        chunks = []
        # Tiny differences between cuDNN convolution runs can change threshold
        # crossings. Restore the caller's settings before yielding each packet.
        with (torch.inference_mode(), torch.backends.cudnn.flags(
            enabled=torch.backends.cudnn.enabled,
            benchmark=False,
            deterministic=True,
            allow_tf32=config.rife_precision == "tf32",
        )):
            if levels and network is None:
                network = _load_rife(config.rife_dir, device)
                if config.rife_precision == "amp":
                    network = torch.autocast(device_type="cuda", dtype=torch.float16)(network)
            interior = _intermediate_brightness(left, right, levels, network) if levels else ()
            start = (index - 1) *1e6 / fps
            for j, current in enumerate(chain(interior, (last_gray,)), start=1):
                end = (index - 1 + j / steps) *1e6 / fps
                reference, events = _step(reference, current, start, end, pair_config, rng)
                if interval and j % interval == 0:
                    reference = current
                chunks.append(events)
                start = end
            packet = torch.cat(chunks)
            packet[:, 2] /= 1e6
            packet = packet.cpu().numpy()
        yield packet
        left, first_gray = right, last_gray
    if index == 0:
        raise ValueError("At least two frames are required.")


def event_sim(frames, fps, save_path=None, *, config=SimulationConfig()):
    if not save_path:
        raise ValueError("Specify a directory with save_path.")
    output = Path(save_path)
    output.mkdir(parents=True, exist_ok=True)

    if any(output.glob("*.npz")):
        raise FileExistsError(f"{output} already contains NPZ files. Choose a new event directory.")

    with TemporaryDirectory(dir=output) as staging:
        count = 0
        for count, packet in tqdm(enumerate(simulate_frames(frames, fps, config), start=1)):
            np.savez(Path(staging) / f"{count:08d}.npz", event_data=packet)
        for file in Path(staging).glob("*.npz"):
            file.rename(output / file.name)
    return count


def _read_video(capture, size):
    expected = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    decoded = 0
    while True:
        ok, bgr = capture.read()
        if not ok:
            if expected > 0 and expected != decoded:
                warnings.warn(f"Decoded {decoded} frames, video metadata reports {expected:g}. Check the source video.")
            return
        decoded += 1
        if size is not None:
            bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_LINEAR)
        yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def simulate_video(video_path, save_path, *, fps=None, config=SimulationConfig(), size=None):
    """Convert a constant-frame-rate video into an event stream. """
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open input video {video_path}")
        if fps is None:
            fps = capture.get(cv2.CAP_PROP_FPS)
        return event_sim(_read_video(capture, size), fps, save_path=save_path, config=config)
    finally:
        capture.release()



# (width, height), contrast threshold, fractional fill factor from the "".
SENSORS = {
    "native": (None, 0.2, 0.2),
    # "DVS": ((128, 128), 0.2, 0.081),
    # "DAVIS240": ((240, 180), 0.11, 0.22),
    # "DAVIS346": ((346, 260), 0.11, 0.22),
    # "SAMSUNG": ((640, 480), 0.275, 0.2),
    # "ATIS": ((480, 360), 0.2, 0.2),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path, help="Directory without existing NPZ files")
    parser.add_argument("--fps", type=float, help="Override the video's constant frame rate")
    parser.add_argument("--sensor", choices=SENSORS, default="native")
    parser.add_argument("--cache-refresh-interval", type=int, default=SimulationConfig.cache_refresh_interval,
                        metavar="K", help="Refresh all pixels after every K sub-steps per source pair. "
                                          "0 keeps signal-only updates until the next pair (default).")
    parser.add_argument("--rife-dir", type=Path, default=SimulationConfig.rife_dir, help="RIFE directory (default: %(default)s)")
    parser.add_argument("--interpolation", choices=("rife", "none"), default="rife", help="none runs ablation E6")
    parser.add_argument(
        "--rife-precision", choices=("fp32", "tf32", "amp"), default="amp",
        help="RIFE only. CUDA TF32 or FP16 autocast can change event triggers and times.",
    )
    parser.add_argument("--alpha", type=float, default=SimulationConfig.alpha,
                        help="Eq. 5 offset for source ranges above 200. Lower ranges always use 1.")
    parser.add_argument("--delta", type=float, help="Override the sensor contrast threshold")
    parser.add_argument("--sigma", type=float, default=SimulationConfig.sigma)
    parser.add_argument("--fill-factor", type=float, help="Override the sensor fill factor (fraction in [0, 1])")
    parser.add_argument("--noise-scale", type=float, default=SimulationConfig.noise_scale,
                        help="Use 0.0005 for background noise.")
    parser.add_argument("--timestamp-scope", choices=("frame", "events"), default=SimulationConfig.timestamp_scope,
                        help="Take the minimum change over the whole image or just emitted pixels")
    parser.add_argument("--timestamp-offset-us", type=float, default=0.0,
                        help="Delay in microseconds, clipped at each sub-frame end. Use 100 for the original v2 delay")
    parser.add_argument("--gamma", type=float, default=SimulationConfig.gamma)
    parser.add_argument("--seed", type=int, default=SimulationConfig.seed)
    args = parser.parse_args()
    size, delta, fill_factor = SENSORS[args.sensor]
    try:
        config = SimulationConfig(
            noise_scale=args.noise_scale,
            timestamp_scope=args.timestamp_scope,
            cache_refresh_interval=args.cache_refresh_interval,
            alpha=args.alpha,
            delta=delta if args.delta is None else args.delta,
            sigma=args.sigma,
            fill_factor=fill_factor if args.fill_factor is None else args.fill_factor,
            timestamp_offset_us=args.timestamp_offset_us,
            gamma=args.gamma,
            seed=args.seed,
            interpolation=args.interpolation,
            rife_dir=args.rife_dir,
            rife_precision=args.rife_precision,
        )
        count = simulate_video(args.video, args.output, fps=args.fps, config=config, size=size)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print(f"Saved {count} event packets to {args.output} (cache interval {config.cache_refresh_interval})")


if __name__ == "__main__":
    main()
    # python event_simu.py "video.mp4" "output/events"
