# Don't Trust the Floor — Neuroevolution AI

[![Release](https://img.shields.io/badge/release-v0.1-blue.svg)](https://github.com/lionfox0914-coder/dont-trust-the-floor-neuroevolution/releases/tag/v0.1)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![uv](https://img.shields.io/badge/env-uv-DE5FE9.svg)](https://docs.astral.sh/uv/)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Showcase-22c55e.svg)](https://lionfox0914-coder.github.io/dont-trust-the-floor-neuroevolution/)

使用 **Neuroevolution（神經演化：遺傳演算法 + 前饋神經網路）** 訓練 AI 遊玩自製 2D 動態生存平台遊戲 **Don't Trust the Floor**，採用 `uv` 管理 Python 3.11 `.venv` 環境，並透過 `np.einsum` 批次向量化推論加速訓練。

🌐 **線上展示頁面 (GitHub Pages)**：https://lionfox0914-coder.github.io/dont-trust-the-floor-neuroevolution/  
📄 **研究小論文 PDF**：[paper/neuroevolution_paper.pdf](paper/neuroevolution_paper.pdf)

---

## 🎮 遊戲機制 (Don't Trust the Floor)
- 地面由 **10 塊獨立地板**組成，地板會隨時間隨機進入 **警告（橘/紅閃爍倒數）** 狀態，倒數結束後 **崩塌成致命岩漿坑**，一段時間後重生。
- 隨著存活時間推進，警告時間縮短、同時崩塌數量增加。
- 玩家或 AI 可進行 **左移 / 右移 / 跳躍**，目標是在閃避崩塌地板的同時收集空中生成的金幣。

---

## 🧠 Neuroevolution 架構與加速
- **神經網路拓撲**：`15 → 24 → 12 → 3`（共 723 個可演化權重/偏差參數）
  - **15 維正規化輸入**：座標 `(x, y)`、速度 `(vx, vy)`、著地狀態、腳下與左右相鄰地板（`offset -2..+2`）危險度、最近安全地板方向、最近金幣相對位移 `(dx, dy)`、左右牆距。
  - **3 維輸出（Sigmoid > 0.5）**：左移、右移、跳躍。
- **遺傳演算法**：精英保留（Elitism）、錦標賽選擇（Tournament Selection, `k=4`）、均勻交配（Uniform Crossover, `p=0.75`）、雙尺度高斯突變（`σ=0.25` 與 `1.5%` 大尺度擾動 `σ=0.8`）。
- **適應度函數**：
  ```text
  Fitness = 0.1 * steps_survived + 25.0 * coins_collected + min(0.005 * distance_moved, 15.0)
  ```
- **向量化加速**：每代快取權重張量並以 `np.einsum("ni,nio->no", h, W) + B` 批次推論，**30 代 × 60 隻 AI（1,800 次完整模擬）於無頭模式僅耗時 12.01 秒**。

---

## 📊 實驗結果摘要
在 30 世代（`pop_size=60`, `seed=42`）訓練後，於 10 個未見過的測試隨機種子（`seed=201..210`）評估結果如下：

| 策略 / 模型 | 平均存活步數 (Mean ± SD) | 平均金幣數 | 平均適應度 (Mean ± SD) | 相對提升 |
| :--- | :---: | :---: | :---: | :---: |
| 隨機基準 (Random Baseline) | 395.3 ± 186.0 | 0.40 | 54.29 ± 30.15 | 1.00× |
| **神經演化 AI (`best_ai.npz`)** | **1,616.7 ± 551.7** | **2.70** | **241.93 ± 107.68** | **4.46× 適應度 / 4.09× 存活** |

<p align="center">
  <img src="paper/fig1_fitness_curve.png" width="48%" alt="Fitness Progression" />
  <img src="paper/fig2_comparison.png" width="48%" alt="Baseline Comparison" />
</p>

---

## 🚀 使用 `uv` 安裝與執行

```powershell
# 1. 建立 / 同步 Python 3.11 虛擬環境（非可編輯安裝，避免 Windows cp950 編碼問題）
uv sync --no-editable

# 2. 視覺化訓練（同時觀看 60 隻 AI 演化，按住 F 快轉，ESC 離開）
uv run --no-sync python -m dont_trust_the_floor.train --generations 30 --pop-size 60

# 3. 無頭模式極速訓練
uv run --no-sync python -m dont_trust_the_floor.train --headless --generations 30 --pop-size 60

# 4. 觀看訓練完成的最佳 AI 遊玩
uv run --no-sync python -m dont_trust_the_floor.play --mode ai --model models/best_ai.npz

# 5. 自己手動遊玩（A/D 或左右鍵移動，W/上鍵/空白鍵跳躍）
uv run --no-sync python -m dont_trust_the_floor.play --mode human
```

---

## 📁 專案結構
```text
dont-trust-the-floor/
├── src/dont_trust_the_floor/
│   ├── game.py              # 遊戲物理引擎、觀測向量與 Pygame 渲染器
│   ├── neuroevolution.py    # MLP 神經網路、遺傳演算法與批次向量化推論
│   ├── train.py             # 訓練入口（支援視覺化與 --headless）
│   └── play.py              # AI 展示 / 手動遊玩入口
├── models/
│   └── best_ai.npz          # 訓練完成之最佳神經網路權重
├── paper/
│   ├── neuroevolution_paper.pdf  # 研究小論文 PDF
│   ├── run_experiment.py         # 可重現實驗與繪圖腳本
│   └── *.csv / *.png             # 訓練數據與圖表
├── docs/
│   └── index.html           # GitHub Pages 展示頁面
├── pyproject.toml
└── uv.lock
```
