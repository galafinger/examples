"""Load pharma-handling-sample and print the fingertip pressure maps.

The dataset is in LeRobot v3.0 and loads with LeRobotDataset. The first
run downloads it (247 MB).

    pip install lerobot
    python examples/03_load_pharma_handling.py --frame 100
"""

import argparse

from lerobot.datasets.lerobot_dataset import LeRobotDataset

REPO_ID = "galafinger/pharma-handling-sample"
FINGERS = ("thumb", "index", "middle", "ring", "little")
PHASES = ("idle", "grasp", "hold", "adjust", "release")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frame", type=int, default=100, help="global frame index")
    args = parser.parse_args()

    ds = LeRobotDataset(REPO_ID)
    print(f"{ds.num_episodes} episodes, {len(ds)} frames")

    frame = ds[args.frame]
    print("task:", frame["task"])

    for side in ("left", "right"):
        # 80 values = 5 fingers x 4x4 taxels, 0-255 (255 is about 356 kPa).
        tips = frame[f"observation.tactile.tips_{side}"].reshape(5, 4, 4)
        contact = frame[f"observation.contact_{side}"]  # 5 flags, 1 = touching
        phase = PHASES[int(frame[f"phase_index_{side}"].item())]

        print(f"\n{side} hand, grasp phase: {phase}")
        for i, finger in enumerate(FINGERS):
            touching = "touching" if int(contact[i].item()) else "free"
            print(f"  {finger:6s} peak taxel {int(tips[i].max().item()):3d} / 255  ({touching})")


if __name__ == "__main__":
    main()
