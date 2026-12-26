# SLAM_2D_SlamToolbox

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `state_spatial.mapping_slam` |
| Learning paradigm (method) | non_learning |
| Role | non-learning baseline (counted apart from the models, decision 41) |
| weights_origin | not_applicable (non-learning) |
| evidence_level | not_applicable |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 5).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | non-learning algorithm |
| Data | simulated tour of a 6-room building (laser + wheel odometry) |
| Verdict | **pass** - below odometry alone |
| Metric | online position RMSE m (lower is better) = **0.1073** (reference: chance / trivial baseline = 1.3948) |
| Compute | CPU, seed 777 |
| Seed repeats (778-781) | 4/4 pass |


## Notes

SLAM Toolbox (Macenski & Jambrecic 2021), ROS 2 Humble package, synchronous mapping node; 87 s run, 50 m driven, 867 scans, output for 1.00 of the scans, largest error 0.23 m, final error 0.01 m (odometry 1.55 m), replay at 2x real time; 46 s CPU; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/ros_base.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/ros_base.py --model slam_toolbox
python - <<'EOF'
import json; print(json.load(open("runs/rosb_slam_toolbox/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
