# Galafinger Labs: dataset examples

Small, runnable examples for the open sample datasets published by
[Galafinger Labs](https://galafinger.com) on Hugging Face.

We record human manipulation data for robot learning: tactile gloves
(fingertip pressure and force), egocentric stereo video, and hand pose.
The data itself lives on Hugging Face. This repository holds only code.

## Datasets

| Dataset | What is inside | Size | Format |
|---|---|---|---|
| [galafinger-manipulation-sample](https://huggingface.co/datasets/galafinger/galafinger-manipulation-sample) | Two tactile gloves + head-mounted stereo video. Six two-handed tabletop tasks, with time-ranged sub-step labels. | 37 episodes, 13.7 min | LeRobot v2.1 |
| [factory-egocentric-sample](https://huggingface.co/datasets/galafinger/factory-egocentric-sample) | Head-mounted stereo video of manual work on a factory floor, with vision-based 3D hand pose and camera calibration. No tactile data. | 7 episodes, 9.0 min | LeRobot v3.0 |
| [pharma-handling-sample](https://huggingface.co/datasets/galafinger/pharma-handling-sample) | Two tactile gloves + phone video. Packing a medicine container into its carton and inspecting ampoule strips. | 5 episodes, about 1 min | LeRobot v3.0 |

All three are CC BY 4.0 and open: no form and no login are needed.
Each dataset card lists its own limitations. Please read them before
drawing conclusions from the data.

## Examples

| Script | Dataset | What it shows |
|---|---|---|
| [`examples/01_read_manipulation_sample.py`](examples/01_read_manipulation_sample.py) | galafinger-manipulation-sample | Reads one episode with `pyarrow` only (no LeRobot) and prints the peak fingertip force inside each labeled sub-step. |
| [`examples/02_load_factory_egocentric.py`](examples/02_load_factory_egocentric.py) | factory-egocentric-sample | Loads the dataset with `LeRobotDataset`, checks which hands have a valid 3D pose, and undistorts one fisheye frame with the factory calibration. |
| [`examples/03_load_pharma_handling.py`](examples/03_load_pharma_handling.py) | pharma-handling-sample | Loads the dataset with `LeRobotDataset` and prints the fingertip pressure maps of both gloves for one frame. |

## Quick start

```bash
git clone https://github.com/galafinger/examples.git
cd examples
pip install -r requirements.txt

python examples/01_read_manipulation_sample.py
```

Example 01 downloads one episode table and the metadata (a few MB).
Examples 02 and 03 use the `lerobot` library, which downloads the dataset
on first use (1.36 GB and 247 MB).

### A note on formats

`galafinger-manipulation-sample` is in LeRobot v2.1. Current `lerobot`
releases read only v3.0, so example 01 reads the files directly instead.
The two newer datasets are in v3.0 and load with `LeRobotDataset`.

## Viewing without code

- Every dataset page on Hugging Face has an episode preview at the top.
- `pharma-handling-sample` also ships each episode as a Rerun recording
  (`rerun/episode_XXXXXX.rrd`). Drag the file into <https://rerun.io/viewer>.

## Custom data

These are small samples. We record custom egocentric and tactile
manipulation datasets on request (your tasks, objects and scenes).

Contact: hello@galafinger.com · <https://galafinger.com>

## License

Code in this repository: MIT (see [LICENSE](LICENSE)).
Datasets: CC BY 4.0, with attribution to Galafinger Labs (see each dataset card for the citation).
