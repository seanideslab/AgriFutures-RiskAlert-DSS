"""用延伸後的 multiple_prices 重跑論文的 causal_chain v2 與 core（程式本體不改），產生 live 面板。
並檢查：論文期間（≤2024-03-28）的部位與特徵必須與論文版逐值一致（延伸資料只能影響之後的日期）。"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from common import INST, MP, PROC, OUT, PAPER_END
import causal_chain, core


def flags(i):
    f = pd.read_csv(f"{MP}/{i}_source_flags.csv", parse_dates=["date"]).set_index("date")
    return f


def build_all(check=True):
    os.makedirs(PROC, exist_ok=True); os.makedirs(f"{OUT}/panel", exist_ok=True)
    P = {}
    for i in INST:
        end = pd.read_csv(f"{MP}/{i}.csv", usecols=["DATETIME"]).DATETIME.max()[:10]
        d, q = causal_chain.build(i, end=end, mp_file=f"{MP}/{i}.csv")
        d.to_csv(f"{PROC}/{i}_v2.csv")
        o = core.build_instrument(i, processed_dir=PROC)
        fl = flags(i)
        # warmup：持有契約價格為合成（SYNTH），或 carry 合成，或決策日後 H+1 日內任一日含合成價（標籤也受影響）
        # 每日（日期, 契約）→ 價格來源；持有契約的價格或 carry 兩腿任一為合成 → synthetic=1
        src = {}
        for _, r in fl.iterrows():
            for cc, ss in (("PRICE_CONTRACT", "SRC_PRICE"), ("CARRY_CONTRACT", "SRC_CARRY"), ("FORWARD_CONTRACT", "SRC_FORWARD")):
                src[(r.name, int(r[cc]))] = r[ss]
        hs = pd.Series([src.get((t, int(c)), "PAPER") for t, c in zip(o.index, o.contract)], index=o.index)
        cs = fl.SRC_CARRY.reindex(o.index).fillna("PAPER"); ps_ = fl.SRC_PRICE.reindex(o.index).fillna("PAPER")
        o["src_held"] = hs
        o["synthetic"] = ((hs == "SYNTH") | (cs == "SYNTH") | (ps_ == "SYNTH")).astype(int)
        o["label_synthetic"] = o.synthetic[::-1].rolling(core.H + 2, min_periods=1).max()[::-1]
        o["paper_period"] = (o.index <= PAPER_END).astype(int)
        P[i] = o
        o.to_csv(f"{OUT}/panel/{i}.csv")
    if check:
        bad = {}
        for i in INST:
            ref = core.build_instrument(i)  if os.path.exists(f"{core.ROOT}/data/processed/{i}_v2.csv") else None
            if ref is None:
                continue
            a = P[i].loc[:PAPER_END, ["n0", "fc_comb", "y"] + core.FEATS]
            b = ref.loc[:PAPER_END, ["n0", "fc_comb", "y"] + core.FEATS]
            diff = (a - b).abs().max().max()
            if not (diff < 1e-9 or np.isnan(diff)):
                bad[i] = float(diff)
        print("paper-period check:", "OK" if not bad else bad)
        if bad:
            raise SystemExit("延伸資料改變了論文期間的結果")
    return P


if __name__ == "__main__":
    build_all()
