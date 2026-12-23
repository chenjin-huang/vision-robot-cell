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
| N2 | Hand-eye calibration / 手眼校正 | error vs ground truth | **PASS** (1 loop) |
| N3 | Sim pick-and-place / 模擬夾取放置 | success over 50 trials + honest status on 10 miss trials | **PASS** (1 loop) |
| N4a | Camera finds the box (sim) / 相機找到盒子（模擬） | pose error, no invented boxes, end-to-end pick and place | **PASS** (1 loop) |
| N4b | Defect detection on real images (MVTec AD, TensorRT) / 真實影像瑕疵偵測 | escape & false-reject rate, ms/frame | **FAIL** (2 loops; gate results: [loop 1](results/N4b/20261221T074047Z_seed189134749/report.md), [loop 2](results/N4b/20261221T075211Z_seed359849570/report.md)) |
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
- Write-up / 完整文章: [Medium](https://medium.com/@cjhuanglab/letting-an-ai-agent-team-write-robot-code-without-grading-its-own-homework-d87f7d0fb6c6) · [dev.to](https://dev.to/cjhuanglab/letting-an-ai-agent-team-write-robot-code-without-grading-its-own-homework-35gd) · [Hashnode](https://cjhuanglab.hashnode.dev/letting-an-ai-agent-team-write-robot-code-without-grading-its-own-homework)

### N2 — Hand-eye calibration in simulation / 模擬中的手眼校正

Gate run [`20261216T220613Z_seed2950764998`](results/N2/20261216T220613Z_seed2950764998/report.md): 20 trials, each with a random camera pose and board mount, 15 robot poses, image and joint-reading noise; fresh seed 2950764998.
關卡執行紀錄如上：20 次試驗，每次都有隨機的相機姿態與標定板安裝位置、15 個手臂姿態，以及影像與關節讀值雜訊。

| | Our solver / 本專案求解器 | Tsai (OpenCV) | Park (OpenCV) |
| --- | --- | --- | --- |
| Failed trials / 失敗試驗 | **0 / 20** | 0 / 20 | 0 / 20 |
| Camera position error, median / 相機位置誤差中位數 | 0.641 mm | 0.535 mm | 0.606 mm |
| Table points, 95th percentile / 桌面點誤差第 95 百分位 | 0.796 mm | 1.211 mm | 0.739 mm |
| Median time / 中位時間 | 0.075 s | 0.048 s | 0.039 s |

- All 7 gate checks passed. The tightest was the cross-check against OpenCV: 0.641 mm vs a limit of 0.803 mm.
  7 項關卡檢查全數通過；餘裕最小的是與 OpenCV 的交叉比對：0.641 毫米，上限 0.803 毫米。
- **Known weakness (stress set, not gated):** with too little rotation between poses (at most 7.2°), no solver refused to answer. Tsai's answers were off by hundreds of mm (obviously wrong); Park's (about 5–13 mm) and ours (2.9–8.2 mm) were plausibly wrong, with no warning to the caller. The N5 spec will require detecting near-degenerate pose sets (refuse, or warn in a way the caller sees).
  **已知弱點（壓力測試，不列入關卡）：**姿態之間旋轉太少（最多 7.2°）時，沒有任何求解器拒絕回答。Tsai 偏差數百毫米（明顯錯誤）；Park（約 5–13 毫米）與本專案（2.9–8.2 毫米）則錯得看似合理，呼叫端也收不到任何警告。N5 規格將要求偵測接近退化的姿態組合（拒絕回答，或以呼叫端看得到的方式發出警告）。

  ![Normal pose set vs low rotation variety / 一般姿態組合與旋轉多樣性不足](posts/N2/media/n2_pose_variety.png)
  *Left: 15 calibration poses at many angles. Right: nearly parallel poses, too little rotation to calibrate.*

  *左：15 個角度各異的校正姿態。右：幾乎平行的姿態，旋轉不足以校正。*

- Simulation only: no lens distortion, exact intrinsics, a perfectly flat board. Real-camera error will be larger (N5).
  僅限模擬：沒有鏡頭畸變、內部參數完全已知、標定板完美平整；實體相機的誤差會更大（N5）。
- Method: OpenCV finds the board in each image; the hand-eye solve is our own (Park–Martin, then non-linear refinement on reprojection error) ([`src/vrc/NOTES_N2.md`](src/vrc/NOTES_N2.md)).
  方法：OpenCV 只負責在影像中找出標定板；手眼求解為本專案自行實作（Park–Martin，再以重投影誤差做非線性精修）。
- Write-up / 完整文章: [Medium](https://medium.com/@cjhuanglab/a-hand-eye-calibration-that-cant-say-i-don-t-know-7044297954c6) · [dev.to](https://dev.to/cjhuanglab/a-hand-eye-calibration-that-cant-say-i-dont-know-jfk) · [Hashnode](https://cjhuanglab.hashnode.dev/a-hand-eye-calibration-that-can-t-say-i-don-t-know)

### N3 — Pick and place in simulation / 模擬中的夾取放置

Gate run [`20261218T225136Z_seed2063777319`](results/N3/20261218T225136Z_seed2063777319/report.md): 50 normal trials (random box size, mass, friction, position and target; noisy pose estimate and joint readings) plus 10 miss trials where the estimate is 20–30 mm off; fresh seed 2063777319.
關卡執行紀錄如上：50 次一般試驗（隨機的盒子尺寸、質量、摩擦、位置與目標；帶雜訊的姿態估計與關節讀值），加上 10 次估計偏差 20–30 毫米的漏抓試驗。

| | Our policy / 本專案策略 | Blind reference / 盲目參考策略 |
| --- | --- | --- |
| Placed, 50 normal trials / 一般試驗放置成功 | **50 / 50** | 50 / 50 |
| Placement error, median / 放置誤差中位數 | 2.49 mm | 2.76 mm |
| Cycle time, median / 週期時間中位數 | 7.60 s | 6.50 s |
| Miss trials: said "done" / 漏抓試驗回報「完成」 | **0 / 10** | 10 / 10 |
| Miss trials: said "failed" / 漏抓試驗回報「失敗」 | **10 / 10** | 0 / 10 |

- All 9 gate checks passed, including 0 arm collisions and 0 false "done" reports over 60 trials.
  9 項關卡檢查全數通過，包括 60 次試驗中 0 次手臂碰撞、0 次錯報「完成」。
- On normal trials the policy and a blind script are indistinguishable; only the miss trials separate them. The policy detects a missed grasp from the gripper joint reading alone.
  在一般試驗中，本專案策略與盲目腳本無法區分；只有漏抓試驗能把兩者分開。策略只靠夾爪關節讀值就能察覺漏抓。
- **Known weaknesses:** an off-centre grip along the jaws reads like a centred one, so a "done" can still be wrong outside the gate's sure-miss trials ([`src/vrc/NOTES_N3.md`](src/vrc/NOTES_N3.md)). The worst placement was 8.86 mm off (only the median is gated).
  **已知弱點：**沿夾爪方向偏離中心的夾持，讀值和置中夾持相同，因此在關卡的「確定漏抓」試驗之外，「完成」仍可能是錯的。最差的一次放置偏差 8.86 毫米（關卡只看中位數）。
- Simulation only: a perfect cuboid, a modelled grip, and a pose estimate that is the true pose plus noise. Camera detection comes in N4, the real arm in N5.
  僅限模擬：完美的長方體、模型化的夾持，姿態估計是真實姿態加雜訊；相機辨識在 N4，實體手臂在 N5。
- Write-up / 完整文章: [Medium](https://medium.com/@cjhuanglab/a-pick-and-place-robot-that-knows-when-it-missed-fd7ec8445d62) · [dev.to](https://dev.to/cjhuanglab/a-pick-and-place-robot-that-knows-when-it-missed-1pco) · [Hashnode](https://cjhuanglab.hashnode.dev/a-pick-and-place-robot-that-knows-when-it-missed)

### N4a — The camera finds the box (simulation) / 相機找到盒子（模擬）

Gate run [`20261219T092445Z_seed2580812158`](results/N4a/20261219T092445Z_seed2580812158/report.md): 50 box trials (random camera, box size, colour, position and lighting; image noise; camera pose from a fresh N2 calibration each trial) plus 100 empty-table trials; each found pose is handed to the N3 policy; fresh seed 2580812158.
關卡執行紀錄如上：50 次盒子試驗（相機、盒子尺寸、顏色、位置與光線皆隨機；影像加雜訊；每次試驗都用 N2 重新校正相機姿態），加上 100 次空桌試驗；找到的姿態直接交給 N3 策略夾取。

| | Our locator / 本專案定位器 | Reference / 參考定位器 |
| --- | --- | --- |
| Wrong poses on a real box / 對真實盒子給錯姿態 | **0 / 50** | 0 / 50 |
| Invented boxes on an empty table / 空桌上捏造盒子 | **0 / 100** | 1 / 100 |
| Boxes found / 找到的盒子 | 49 / 50 | 49 / 50 |
| Placed end to end by N3 / N3 端到端放好 | **49 / 50** | 49 / 50 |
| Position error, median / 位置誤差中位數 | 0.57 mm | 0.37 mm |
| Yaw error, median / 偏航誤差中位數 | 0.53° | 0.12° |
| Time per image, median / 每張影像時間中位數 | 9.9 ms | 27.6 ms |

- All 12 gate checks passed, including 0 arm collisions and 0 joint-limit violations end to end.
  12 項關卡檢查全數通過，包括端到端 0 次手臂碰撞、0 次關節超限。
- Calibration's share of the error: position median 0.43 mm with the true camera pose, 0.57 mm with the calibrated one.
  誤差有多少來自校正：位置誤差中位數用真實相機姿態為 0.43 毫米，用校正後的姿態為 0.57 毫米。
- **Known weaknesses:** the missed-box check passed with zero margin (1 of 44 clearly visible boxes missed; the reference found it). In the stress set (not gated), one near-square box came out 11.0° off in yaw, a wrong pose by the rule, which N3 still placed. Boxes close to the table's colour or touching the arm in the image can be missed (5 of 10 table-coloured boxes were found in the stress set); boxes partly out of view are always refused ([`src/vrc/NOTES_N4a.md`](src/vrc/NOTES_N4a.md)).
  **已知弱點：**漏找檢查的餘裕是零（44 個清楚可見的盒子漏了 1 個，參考定位器找到了它）。壓力測試（不計入關卡）中，一個接近正方形的盒子偏航差 11.0°，依規則算姿態錯誤，但 N3 仍放好了它。顏色接近桌面或在影像中碰到手臂的盒子可能漏找（壓力測試中顏色接近桌面的 10 個找到 5 個）；部分在畫面外的盒子一律拒答。
- Simulation only: one flat-coloured cuboid on a clean table, simulated lighting. Defect detection on real images is N4b; the real camera and arm come in N5.
  僅限模擬：乾淨桌面上單一顏色均勻的長方體，光線為模擬。真實影像的瑕疵偵測在 N4b；真實相機與手臂在 N5。
- Write-up / 完整文章: [Medium](https://medium.com/@cjhuanglab/the-camera-finds-the-box-and-says-so-when-there-isnt-one-eb48bd7322f0) · [dev.to](https://dev.to/cjhuanglab/the-camera-finds-the-box-and-says-so-when-there-isnt-one-8gf) · [Hashnode](https://cjhuanglab.hashnode.dev/the-camera-finds-the-box-and-says-so-when-there-isn-t-one)

### N4b — Defect detection on real images / 真實影像瑕疵偵測 — FAIL

Two gate runs on MVTec AD (MVTec AD, Bergmann et al., CVPR 2019, CC BY-NC-SA 4.0): [loop 1](results/N4b/20261221T074047Z_seed189134749/report.md) (seed 189134749) and [loop 2](results/N4b/20261221T075211Z_seed359849570/report.md) (seed 359849570). Trained on good parts only; per gated category, 20 stratified splits, 30% with labels to `calibrate()` and 70% scored; TensorRT FP16 engine on an RTX 5080, nearest-patch distance in FP32, no PyTorch at inference.
兩次關卡執行如上：只用良品訓練；每個計分類別切分 20 次，30% 連同標籤交給 `calibrate()`，70% 計分；RTX 5080 上的 TensorRT FP16 引擎，最近鄰距離保留 FP32，推論時不用 PyTorch。

| | metal_nut, loop 1 / 2 | transistor, loop 1 / 2 |
| --- | --- | --- |
| Escape (limit) / 漏檢率（門檻） | 1.09% / **2.58%** (≤ 2%) | **5.71% / 5.71%** (≤ 4%) |
| False reject (≤ 10%) / 誤剔率 | 9.67% / 4.00% | 5.71% / 2.74% |
| Best-threshold escape / 最佳門檻漏檢率 | 0.86% / 1.02% | 2.14% / 2.50% |
| AUROC (reference) / AUROC（參考） | 0.9979 / 0.9974 (0.9985 / 0.9981) | 0.9943 / 0.9949 (0.9934 / 0.9939) |
| Median time per image / 每張影像時間中位數 | 3.84 / 3.84 ms | 3.34 / 3.46 ms |

- Failed on escape in both loops; every other gated check passed. At the best threshold (picked on the evaluation split, not deployable) both categories would pass: the failure is the calibration threshold rule, not the scores.
  兩輪都卡在漏檢率，其他計分檢查全數通過。用最佳門檻（在評估集上挑選，無法實際部署）兩個類別都會通過：失敗的是校準門檻規則，不是分數。
- Screw is reported, not gated (Decision 13): best-threshold escape 10.48% / 9.04% at 10% false reject.
  Screw 只報告、不計分（決策 13）：誤剔率 10% 時，最佳門檻漏檢率為 10.48%／9.04%。
- Closed after the 2 loops allowed (Decision 4); limits unchanged after the builder submitted (Decision 3). Candidate follow-up, not started: a threshold from held-out good parts.
  在允許的 2 輪後結案（決策 4）；建構代理提交後門檻未變（決策 3）。可能的後續（尚未開始）：用保留的良品設定門檻。
- Write-up / 完整文章: [Medium](https://medium.com/@cjhuanglab/the-scores-were-good-enough-the-threshold-wasnt-012527dab1c5) · [dev.to](https://dev.to/cjhuanglab/the-scores-were-good-enough-the-threshold-wasnt-1991) · [Hashnode](https://cjhuanglab.hashnode.dev/the-scores-were-good-enough-the-threshold-wasn-t)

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
