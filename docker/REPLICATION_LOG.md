---
venue: ICRA
year: 2025
repo: PRBonn__enm-mcl
url: https://github.com/PRBonn/enm-mcl
commit: 564f261
paper: Improving Indoor Localization Accuracy by Using an Efficient Implicit Neural Map Representation
languages: Python, C++
ros: none
upstream_docker: none
replication_files: Dockerfile, Dockerfile.dockerignore, docker/run_demo.sh, docker/fetch_data.py, docker/check_results.py, docker/constraints.py, docker/suggested_fixes.patch
base_image: python:3.10-slim-bookworm
gpu_required: "yes (the released code stops without a GPU; one-word fix in docker/suggested_fixes.patch)"
data: downloaded (5 test sequences 335 MB, released map model 12 MB, public server of the authors)
demo: the paper's localization experiment (Table I), 5 sequences x 5 seeds with the released map, plus an independent evaluation
run_command: docker build -t osrr/prbonn__enm-mcl:demo . && docker run --rm --init --gpus all --user "$(id -u):$(id -g)" -v "$PWD/data:/opt/enm-mcl/data" -v "$PWD/results:/opt/enm-mcl/results" osrr/prbonn__enm-mcl:demo
result: success
result_detail: "25 of 25 runs localized; mean location/yaw RMSE per sequence 1.93/0.42, 4.13/0.60, 3.04/0.73, 5.84/1.01, 2.37/0.55 (cm/deg) against 1.96/0.41, 4.18/0.60, 3.05/0.74, 5.82/0.97, 2.40/0.54 in Table I"
fixes: none in the upstream code; pip install with the pins of environment.yml instead of conda, only the imported packages
image_size: 6.3 GB
build_minutes: 7
work_minutes: 36
date: "2026-12-27"
---

## Summary

The localization results of the paper (Table I, ENM-MCL rows) are reproduced with the authors' code, data and released map model. All 25 runs (5 sequences, 5 seeds) succeed, and every mean error is within 0.05 cm and 0.04° of the paper. The map was not trained here, and the baselines were not run (they are not in the repository).

## Repository

Python particle filter with a PyTorch observation model and a small C++ module (pybind11) for motion and resampling. `run_loc.sh` is the paper's experiment: 80000 particles, reduced to 1000 after convergence. HEAD is the commit used. The paper names the tag `icra25-release`, which is the same commit.

## Steps

1. The pass criterion was written before the first run: 25 of 25 runs finish, success 100 % per sequence, mean location RMSE within max(10 %, 0.3 cm) and mean yaw RMSE within max(10 %, 0.05°) of Table I, and an independent evaluator within 0.02 of upstream's.
2. The image installs the versions pinned in `environment.yml` with pip (PyTorch 2.6.0+cu118), only for the packages that the code imports, and compiles the C++ module with the upstream `make`. It built at the first try.
3. Probe on sequence 2 (the longest) with seed 42, which is not in the paper's set, twice: 57 s per run, 4.6 GB RAM, 4.6 GB GPU memory.
4. Full set with the unmodified `run_loc.sh`: 21 minutes.
5. The download step was tested with empty folders and one run of sequence 3 (3.10 cm, 0.76°).

## Result

Mean ± standard deviation over five seeds. Success is 5/5 on every sequence, as in the paper.

| Sequence | Location RMSE (cm) | Paper | Yaw RMSE (°) | Paper | Convergence (s) |
|---|---|---|---|---|---|
| 1 | 1.93 ± 0.02 | 1.96 ± 0.07 | 0.42 ± 0.00 | 0.41 ± 0.00 | 3.1 to 3.4 |
| 2 | 4.13 ± 0.03 | 4.18 ± 0.06 | 0.60 ± 0.01 | 0.60 ± 0.01 | 7.3 to 10.1 |
| 3 | 3.04 ± 0.02 | 3.05 ± 0.03 | 0.73 ± 0.02 | 0.74 ± 0.01 | 7.9 to 9.3 |
| 4 | 5.84 ± 0.09 | 5.82 ± 0.12 | 1.01 ± 0.07 | 0.97 ± 0.08 | 6.9 to 18.4 |
| 5 | 2.37 ± 0.01 | 2.40 ± 0.02 | 0.55 ± 0.01 | 0.54 ± 0.01 | 12.1 to 14.2 |

The independent evaluator (`docker/check_results.py`, numpy only, ground truth from the json files) agrees with `eval_localization.py` within 0.02 on every sequence mean.

```
SEQ 4: 5.84 ± 0.09 cm / 1.01 ± 0.07 deg, success 5/5 | paper 5.82 / 0.97 | ok
SEQ 5: 2.37 ± 0.01 cm / 0.55 ± 0.01 deg, success 5/5 | paper 2.40 / 0.54 | ok
[demo] RESULT: PASS
```

Speed on a Quadro P3000 with 2 CPU cores (machine load about 2 to 3), reported only: 1.1 Hz before convergence, 97 Hz after it, 79 Hz on average on sequence 1. The paper gives 4.0, 250 and 180.2 Hz on a Quadro RTX 5000. The LiDAR data has about 10 scans per second, so on this GPU tracking is faster than real time and global localization is not.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/PRBonn__enm-mcl.git
cd PRBonn__enm-mcl
docker build -t enm-mcl .
mkdir -p data results
docker run --rm --init --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/data:/opt/enm-mcl/data" -v "$PWD/results:/opt/enm-mcl/results" enm-mcl
```

The first run downloads 350 MB and checks the SHA-256 values. A GPU with 6 GB is enough. For one run only, add `bash docker/run_demo.sh probe <sequence> <seed> <tag>`.

## Limitations / notes

How the numbers are computed (this paper does not say it):

- The first 20 s of every sequence are left out, whatever the convergence time. The authors describe this convention, with a failure limit of 50 cm and 5°, in their earlier IR-MCL paper (RA-L 2023). All runs converged before that. Counted from convergence instead, the errors are similar except on sequence 4, where the three runs that converged early (6.9 to 8.2 s) have 7.8 to 8.3 cm instead of 5.9 cm.
- Frames in which the robot hardly moves (1 cm and 1° or less) are left out: 6 % (sequence 4) to 22 % (sequence 3) of the frames after 20 s.
- A run is a success if its location RMSE is at most 30 cm (a comment in the code says 0.5 m). There is no trajectory alignment, which is the strict choice.
- "Converged" means a position spread of the particles below 0.3 m; it does not check that the pose is right.

Other notes:

- The seed sets the initial particles, but not the motion noise of the C++ module, which uses `std::random_device`. Two runs with seed 42 on sequence 2 gave 4.03 and 4.30 cm. Exact repetition is not possible without a code change.
- The paper gives a convergence time of 3.6 s; its text says sequence 1 and the caption of Fig. 5 says sequence 5. Our times fit sequence 1.
- `run_localization.py` says that it saves `loc_results.npz`, but it writes only the trajectory text files.
- The data and the map model come without a licence file, so they are fetched at run time and are not in the image.
- Not run: map training, `eval_map.py`, the baselines, the CPU-only path (tried later, see "Test of this branch").

## Reviewer note (2026-12-27)

All 25 trajectories were scored again with separate code against the authors' ground-truth files (interpolated poses, no alignment, from 20 s on); all five sequence means equal the table to two decimals. The fixed 20 s start and the `std::random_device` in the C++ module are confirmed in the source. `success` covers the ENM-MCL rows of Table I, not the map training or the comparison with the baselines.

## Test of this branch

2026-12-28, on a second computer (RTX 3090, shared with other jobs), containers with 2 CPU cores and 24 GB of memory. The image was built from a fresh clone of this branch and ran with the command of the `Dockerfile` header and empty `data` and `results` folders. The full set was run twice with the unmodified `run_loc.sh`: before and after the last additions to the scripts (they print more text; no limit was changed).

| Sequence | Paper (cm / °) | First full set | Second full set (fresh clone) |
|---|---|---|---|
| 1 | 1.96 ± 0.07 / 0.41 ± 0.00 | 1.92 ± 0.06 / 0.42 ± 0.00 | 1.97 ± 0.04 / 0.42 ± 0.00 |
| 2 | 4.18 ± 0.06 / 0.60 ± 0.01 | 4.13 ± 0.10 / 0.60 ± 0.01 | 4.14 ± 0.08 / 0.60 ± 0.01 |
| 3 | 3.05 ± 0.03 / 0.74 ± 0.01 | 3.01 ± 0.06 / 0.73 ± 0.00 | 3.08 ± 0.06 / 0.74 ± 0.01 |
| 4 | 5.82 ± 0.12 / 0.97 ± 0.08 | 5.81 ± 0.12 / 1.01 ± 0.08 | 5.84 ± 0.11 / 0.98 ± 0.03 |
| 5 | 2.40 ± 0.02 / 0.54 ± 0.01 | 2.43 ± 0.04 / 0.55 ± 0.01 | 2.42 ± 0.05 / 0.55 ± 0.01 |

- All runs succeed, both sets end with `[demo] RESULT: PASS`, and `eval_localization.py` and `check_results.py` agree. For the first set, a third evaluation against the `seq_*_gt_pose.txt` files with interpolated poses gives the same means.
- The first set took 8 minutes with the download and used at most 4.9 GB of GPU memory.
- Speed on this shared computer, as context only (five runs of sequence 1 of the first set): 6.4 to 7.4 Hz before convergence, 244 to 295 Hz after it, 233 to 279 Hz on average. The paper has 4.0, 250 and 180.2 Hz on a Quadro RTX 5000.
- Convergence on sequence 1: 3.1 to 3.6 s, on sequence 5: 11.4 to 14.1 s (first set).
- Frames with almost no motion: if they are included, with the last written pose held (our own approximation; the filter itself still applies the odometry in these frames), the means are 1.89, 4.13, 3.53, 6.56 and 3.31 cm.
- **Without a GPU** the released code stops in `mapping/map.py` (`torch.load`: "Attempting to deserialize object on a CUDA device"). With `map_location=self.device`, one run of sequence 1 (seed 52000) works on 2 CPU cores: 1.94 cm, 0.41°, converged after 3.27 s, 0.09 Hz before and 4.6 Hz after convergence, 6.4 minutes, 5.6 GB of memory.
- **Seed**: two runs of sequence 2 with seed 42 gave 4.23 and 4.10 cm with the released code. With the seed passed to the C++ module, two runs with seed 42 wrote identical trajectory files on sequence 2 (4.15 cm) and on sequence 4 (5.90 cm); seed 43 gave 4.18 cm on sequence 2. If the module was built before, `localization/mcl/build` must be deleted first, because `make` does not see changes in the C++ files.
- Both changes are in `docker/suggested_fixes.patch`. They are not applied in the image. An image built from this branch with the patch applied by `git apply` also gave two identical files (sequence 3, seed 5200: 3.01 cm) and passed the loading of the map without a GPU.
