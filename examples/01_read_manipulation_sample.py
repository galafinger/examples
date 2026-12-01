"""Read one episode of galafinger-manipulation-sample without LeRobot.

The dataset is in LeRobot v2.1 (one parquet file per episode), so this
script reads the files directly with pyarrow and numpy.

It downloads one episode table and the metadata, then prints the peak
right-hand fingertip force inside each labeled sub-step of the episode.

    pip install huggingface_hub pyarrow numpy
    python examples/01_read_manipulation_sample.py --episode 5
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

REPO_ID = "galafinger/galafinger-manipulation-sample"
FINGERS = ("thumb", "index", "middle", "ring", "little")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episode", type=int, default=5, help="episode index, 0-36")
    args = parser.parse_args()

    episode_file = f"data/chunk-000/episode_{args.episode:06d}.parquet"
    root = Path(
        snapshot_download(
            REPO_ID,
            repo_type="dataset",
            allow_patterns=[episode_file, "meta/*"],
        )
    )

    table = pq.read_table(root / episode_file)

    def col(name: str) -> np.ndarray:
        return np.array(table.column(name).to_pylist(), dtype=np.float32)

    # observation.state: 58 values per frame, 30 Hz. Names are in meta/info.json.
    state = col("observation.state")
    info = json.loads((root / "meta" / "info.json").read_text())
    names = info["features"]["observation.state"]["names"]

    def ix(prefix: str) -> list[int]:
        return [i for i, n in enumerate(names) if n.startswith(prefix)]

    right_bend = state[:, ix("right_bend_")]  # (N, 5) finger flex, 0 = open, 1 = fist
    right_force = state[:, [names.index(f"right_{f}_fz") for f in FINGERS]]  # (N, 5) newtons

    # Fingertip pressure maps: 5 fingers x 4x4 taxels, 0-255 (255 is about 356 kPa).
    right_tips = col("observation.tactile.tips_right").reshape(-1, 5, 4, 4)
    left_tips = col("observation.tactile.tips_left").reshape(-1, 5, 4, 4)

    print(f"episode {args.episode}: {len(state)} frames at {info['fps']} fps")
    print(f"  state {state.shape}, right bend {right_bend.shape}, right force {right_force.shape}")
    print(f"  tactile maps: left {left_tips.shape}, right {right_tips.shape}")

    # Sub-step labels: time ranges per episode in meta/annotations.jsonl.
    ranges = [
        json.loads(line)
        for line in (root / "meta" / "annotations.jsonl").read_text().splitlines()
        if line.strip()
    ]
    steps = [r for r in ranges if r["episode_index"] == args.episode]

    print("\nPeak right-hand fingertip force inside each sub-step:")
    for r in steps:
        f0, f1 = r["frame_0"], r["frame_1"]
        peak = right_force[f0:f1].max() if f1 > f0 else float("nan")
        print(f"  {r['subtask']:32s} frames {f0:4d}-{f1:4d}  peak {peak:5.1f} N")

    # Video frame k of videos/chunk-000/observation.images.head/episode_XXXXXX.mp4
    # matches row k of this table (camera-glove sync is 0.1-0.2 s).


if __name__ == "__main__":
    main()
