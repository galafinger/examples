"""Load factory-egocentric-sample and undistort one fisheye frame.

The dataset is in LeRobot v3.0 and loads with LeRobotDataset. The first
run downloads it (1.36 GB).

    pip install lerobot opencv-python huggingface_hub
    python examples/02_load_factory_egocentric.py --frame 11000
"""

import argparse
import json

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset

REPO_ID = "galafinger/factory-egocentric-sample"
CAMERA = "observation.images.head_left"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frame", type=int, default=11000, help="global frame index")
    parser.add_argument("--out", default="head_left_undistorted.jpg")
    args = parser.parse_args()

    ds = LeRobotDataset(REPO_ID)
    print(f"{ds.num_episodes} episodes, {len(ds)} frames")

    frame = ds[args.frame]
    print("task:", frame["task"])

    # Hand pose is vision-based and missing in some frames (episodes 0-2 have
    # none: dark work gloves). Absent hands are zero-filled, so check the flag.
    state = frame["observation.state"]  # (188,): left hand [0:94], right hand [94:188]
    for side, start in (("left", 0), ("right", 94)):
        present = bool(frame[f"observation.hand_present.{side}"].item())
        if present:
            joints = state[start : start + 63].reshape(21, 3)  # metres, head_left camera frame
            wrist = [round(float(v), 3) for v in joints[0]]
            print(f"{side} hand: 3D pose valid, wrist at {wrist} m")
        else:
            print(f"{side} hand: no 3D pose in this frame")

    # Factory calibration: OpenCV fisheye model (k1-k4), already adjusted for
    # the 1600x900 crop. The stereo pair is not rectified.
    cal_path = hf_hub_download(REPO_ID, "meta/camera_intrinsics.json", repo_type="dataset")
    with open(cal_path) as f:
        cam = json.load(f)["cameras"][CAMERA]
    K, D = np.array(cam["K"]), np.array(cam["D"])

    img = (frame[CAMERA].permute(1, 2, 0).numpy() * 255).astype(np.uint8)  # RGB
    K_new = K.copy()
    K_new[:2, :2] *= 0.6  # wider output view
    undistorted = cv2.fisheye.undistortImage(img, K, D, Knew=K_new, new_size=(1600, 900))

    cv2.imwrite(args.out, cv2.cvtColor(undistorted, cv2.COLOR_RGB2BGR))
    print("saved", args.out)


if __name__ == "__main__":
    main()
