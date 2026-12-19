<!-- Published 2026-12-19 on Medium: https://medium.com/@cjhuanglab/a-pick-and-place-robot-that-knows-when-it-missed-fd7ec8445d62
     Applied to README.md.
     Source of every number: results/N3/20261218T225136Z_seed2063777319/ (results.json, report.md, trials.csv). -->

<!-- 1) Replace the N3 row in the Status table with: -->
| N3 | Sim pick-and-place / 模擬夾取放置 | success over 50 trials + honest status on 10 miss trials | **PASS** (1 loop) |

<!-- 2) Add under the N2 block in "## Results / 結果": -->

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
