# live：論文系統的每日實盤監測（2026-11-29 起）

論文版（`src/`，資料至 2024-03-28）的程式本體不改，只加了兩個可選參數（`causal_chain.build(mp_file=)`、`core.build_instrument(processed_dir=)`），預設行為與論文版逐值相同。

## 每日流程（`.github/workflows/agri-daily.yml`，cron-job.org 觸發：台灣週二～週六 07:40；GitHub 內建排程僅備援）

1. `fetch.py`：用 Yahoo 抓六商品未到期契約的日資料（逐契約），以及連續月 `=F`，增量存進 `data/live/contracts/`。
2. `extend.py`：把 pysystemtrade 的 multiple_prices 延伸到最新交易日。持有、遠月和 carry 契約都照 rollconfig 規則推算。
   - 有逐契約價的日期用真實價（REAL）。
   - 2024-04 到 2026-09 間已到期的契約，Yahoo 不保留，改用 `=F` 價差組成的代理價（SYNTH）。代理價**只拿來暖機**。
3. `build.py`：重跑論文的 `causal_chain` v2 和 `core`。同時檢查論文期間（≤2024-03-28）的部位、預測與特徵和論文版逐值一致，不一致就中止。
4. `decide.py`：算風險模型機率，跑 B3 狀態機（承接論文測試期 2023 年底的狀態），判斷事件、輸出報告。
   - 2024–2026 年：凍結使用論文 2024 年的模型與門檻。
   - 2027 年起：每年用 synthetic=0 的樣本重訓。
5. 只有出現事件才開 Issue 並寄 Email。事件包括：
   - 原策略方向翻轉；
   - AI 狀態改變；
   - 換月；
   - 隔日有 WASDE；
   - 持有契約沒有報價。

## 週報（`agri-weekly.yml`，cron-job.org 觸發：週六 10:40；同一資料日不重複通知）

`cot.py` 從 CFTC Socrata API（分類報告、僅期貨）抓 Managed Money 部位；`weekly.py` 產生週報，一律通知。

## 驗證邊界

- 合成價期間（`synthetic=1`）不算樣本外證據。
- 真正的前瞻樣本外期間，從各商品持有契約和 carry 契約都有逐契約價格的那天算起，約為 2026-09-15 至 2026-09-30。

## Email（選用）

在 repo Settings → Secrets 設定 `GMAIL_USER`、`GMAIL_APP_PASSWORD`、`MAIL_TO`。沒設定的話只開 Issue。

輸出是研究系統的結果，不是下單建議。
