# Resume Bullets

Use only statements that still match the reviewed, reproducible repository. Do not add
synthetic performance numbers to a resume.

## A. 盈萃科技｜中文版本

- 以 Python／Pandas 建置模組化台股量化研究流程，涵蓋 OHLCV 資料驗證、台股代號
  正規化、技術與相對市場特徵、每週股票排序及含現金部位的 Top-K 組合回測。
- 明確定義「t 日收盤後產生訊號、t+1 日開盤執行」，並以 pytest 驗證修改未來資料
  不會改變歷史特徵與訊號，降低 look-ahead bias 與 target leakage 風險。
- 實作可設定買賣手續費、台股賣出交易稅與滑價的成本模型，紀錄 turnover、曝險、
  交易次數、回撤與相對 0050 績效，支援 Ubuntu／WSL 及 GitHub Actions 離線測試。
- 以 0050 與 20 檔靜態台股建立 33 期 expanding-window 實驗，保留最後 7 期固定
  sequential test；如實呈現 Logistic 與非線性模型 AUC 接近 0.5、策略落後 benchmark
  的負面結果，避免使用測試集挑模型或只報告最佳參數。

## B. RADIANT KNIGHT | English version

- Built a modular Python/Pandas time-series research pipeline covering validated OHLCV
  panels, causal features, next-open targets, weekly cross-sectional ranking, and
  transaction-cost-aware long-only portfolio simulation.
- Enforced close(t) signal / open(t+1) execution semantics and added pytest regression
  tests proving that future-data mutations do not change past features or signals.
- Executed 33 purged expanding-window folds on 20 static Taiwan stocks plus 0050, with
  Logistic Regression and HistGradientBoosting refitted per fold and the final seven
  folds reserved as a sequential test.
- Reported the negative result transparently—test ROC AUC remained near 0.5 and every
  strategy underperformed 0050—while packaging reproducible Linux/WSL commands and
  `ubuntu-latest` CI for ruff, 15 offline tests, and a deterministic smoke backtest.
