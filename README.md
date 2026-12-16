# vision-robot-cell

A desktop cell where a camera finds defective parts and a low-cost robot arm (SO-101) removes them.
It is built first in simulation, then run on the real arm. Each milestone ends with a measured gate
that an independent evaluator checks before anything is published.

桌上型視覺引導機械手臂工作站：相機找出瑕疵品，低成本機械手臂（SO-101）將其移除。
先在模擬中完成，再移植到實體手臂。每個里程碑都以可量測的關卡結束，由獨立的評估流程驗證後才公開。

## Status / 進度

| Milestone | Topic | Gate | Status |
| --- | --- | --- | --- |
| N1 | Frames and kinematics (sim) / 座標系與運動學（模擬） | IK accuracy, limits, speed | spec draft |
| N2 | Hand-eye calibration / 手眼校正 | error vs ground truth | — |
| N3 | Sim pick-and-place / 模擬夾取放置 | success over 100 trials | — |
| N4 | Edge defect perception / 邊緣瑕疵偵測 | escape & false-reject rate, ms/frame | — |
| N5 | Real arm bring-up / 實體手臂啟動 | repeatability (mm) | — |
| N6 | Sim-to-real transfer / 模擬到真實 | sim vs real success | — |
| N7 | Demo cell / 展示工作站 | throughput, escape rate | — |

## Results / 結果
Every number here comes from a file in `results/`. 此處所有數字皆來自 `results/` 中的檔案。

_None yet. 尚無。_

## How this repo works
- `specs/` — what each milestone must achieve; frozen once approved.
- `src/`, `sim/` — implementation (builder agent).
- `eval/`, `results/` — evaluation harness and results (evaluator agent only).
- `board/` — task status and decisions.
- `config/safety.yaml` — hard limits for the real arm (human-owned).
- `CLAUDE.md`, `.claude/agents/` — rules for the AI agent team that helps build this project.

## Setup
```
conda create -n vrc python=3.12 -y && conda activate vrc
pip install -r requirements.txt
python eval/N1/evaluate.py --solver eval.N1.reference_dls:solve --mode smoke   # checks the harness
```

Robot model: MuJoCo Menagerie `robotstudio_so101` (see `sim/models/so101/LICENSE`).
