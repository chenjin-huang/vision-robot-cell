# vision-robot-cell

A desktop cell where a camera finds defective parts and a low-cost robot arm (SO-101) removes them.
It is built first in simulation, then run on the real arm. Each milestone ends with a measured gate
that an independent evaluator checks before anything is published.

桌上型視覺引導機械手臂工作站：相機找出瑕疵品，低成本機械手臂（SO-101）將其移除。
先在模擬中完成，再移植到實體手臂。每個里程碑都以可量測的關卡結束，由獨立的評估流程驗證後才公開。

## Status / 進度

| Milestone | Topic | Gate | Status |
| --- | --- | --- | --- |
| N1 | Frames and kinematics (sim) / 座標系與運動學（模擬） | IK accuracy, limits, speed | **PASS** (1 loop) |
| N2 | Hand-eye calibration / 手眼校正 | error vs ground truth | — |
| N3 | Sim pick-and-place / 模擬夾取放置 | success over 100 trials | — |
| N4 | Edge defect perception / 邊緣瑕疵偵測 | escape & false-reject rate, ms/frame | — |
| N5 | Real arm bring-up / 實體手臂啟動 | repeatability (mm) | — |
| N6 | Sim-to-real transfer / 模擬到真實 | sim vs real success | — |
| N7 | Demo cell / 展示工作站 | throughput, escape rate | — |

## Results / 結果
Every number here comes from a file in `results/`. 此處所有數字皆來自 `results/` 中的檔案。

### N1 — Inverse kinematics in simulation / 模擬中的逆向運動學

Gate run [`20261216T021544Z_seed1014274369`](results/N1/20261216T021544Z_seed1014274369/report.md), 100 random reachable targets (position + approach axis), fresh seed 1014274369.
關卡執行紀錄如上，100 個隨機可達目標（位置 + 夾爪接近方向），每次執行使用新的隨機種子。

| | Our solver / 本專案求解器 | Simple DLS baseline (finite-difference Jacobian) / 簡單 DLS 基準（有限差分 Jacobian） |
| --- | --- | --- |
| Unsolved targets / 未解出目標 | **0 / 100** | 11 / 100 |
| Median time per `solve()` / 每次求解中位時間 | **0.85 ms** | 8.49 ms |
| Joint-limit violations / 超出關節極限 | 0 | 0 |

- All 7 gate checks passed: failures, position error (median and 95th percentile), joint limits, speed, cross-check against the reference, reproducibility in a fresh process.
  7 項關卡檢查全數通過。
- Every target was solved on the first attempt, from the home pose.
  每個目標都在第一次嘗試、從初始姿態出發就解出。
- Stress set (near joint limits and near singular poses, not gated): 20 / 20 solved.
  壓力測試（接近關節極限與奇異姿態，不列入關卡）：20 / 20 解出。
- Position error is at floating-point rounding level (median 2.3e-16 m), because in simulation the robot model is exact.
  This is not the accuracy of the real arm; N5 will measure that, and millimetre-level error is expected there.
  位置誤差接近浮點數捨入誤差（中位數 2.3e-16 m），原因是模擬中的機械手臂模型是完全精確的；這不代表實體手臂的精度，實體誤差將在 N5 量測，預期為毫米等級。
- Method: closed-form geometric initial guesses (including elbow-up／elbow-down, 手肘朝上／朝下), refined with Levenberg–Marquardt inside the joint limits ([`src/vrc/NOTES_N1.md`](src/vrc/NOTES_N1.md)).
  方法：以幾何閉式解產生初始猜測，再以 Levenberg–Marquardt 在關節極限內精修。

## How this repo works
- This project is built with an AI agent team: a builder agent writes the code, an independent evaluator agent runs each gate, and CJ writes the specs and approves every step (see `CLAUDE.md`). For N1, the test harness was written and checked against deliberately broken solvers before any solver code existed; an independent evaluator agent then ran the gate once on a fresh random seed.
  本專案由 AI 代理團隊協助打造：建構代理撰寫程式碼，獨立的評估代理執行每個關卡，CJ 撰寫規格並核准每個步驟（見 `CLAUDE.md`）。N1 的測試框架在任何求解器程式碼出現前就已寫好，並用刻意寫錯的求解器驗證過；之後由獨立的評估代理在全新隨機種子上只執行一次關卡。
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
