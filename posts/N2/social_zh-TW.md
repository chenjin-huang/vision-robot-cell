<!-- Posted 2026-12-17/18; links to the Medium article published 2026-12-17: https://medium.com/@cjhuanglab/a-hand-eye-calibration-that-cant-say-i-don-t-know-7044297954c6
     Facebook／Threads 短文。
     數字來自 results/N2/20261216T220613Z_seed2950764998/。 -->

視覺引導機械手臂工作站，第二個里程碑：手眼校正（模擬）✅

關卡通過：20 組隨機相機配置、加上影像與關節雜訊，相機位置誤差中位數 0.641 毫米。大約是 OpenCV 的水準：位置略差（Tsai 0.535、Park 0.606 毫米），但桌面點誤差比 Tsai 好（0.80 對 1.21 毫米）。

最有價值的發現在壓力測試：手臂姿態之間旋轉最多只有 7.2°，資訊不足以可靠校正。結果沒有任何求解器拒絕回答。OpenCV 的 Tsai 回傳偏差數百毫米的答案，一看就知道錯；OpenCV 的 Park（約 5–13 毫米）和我們的求解器（2.9–8.2 毫米）錯得看起來很合理，呼叫端卻收不到任何警告。只有 Tsai 的試驗在日誌印出「Not enough informative motions」。三個求解器中，有兩個給出了可信的錯誤答案。

附圖：左為 15 個角度各異的校正姿態；右為幾乎平行的姿態，旋轉不足以校正。

只出現在日誌裡的警告，等於沒有警告。所以我決定：到了實體手臂（N5），校正程式必須拒絕回答，或以呼叫端看得到的方式發出警告。

程式碼與原始結果：https://github.com/chenjin-huang/vision-robot-cell
