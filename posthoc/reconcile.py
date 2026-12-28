"""Sample reconciliation: from the B3 decision log to the forecast evaluation sample.

    python posthoc/reconcile.py        # writes posthoc/outputs/sample_reconciliation.csv

Every calendar record from 2008 on is assigned to one step only, so the rows add up. `status` counts use the log's own
data-quality flag, which also takes one value per record.
"""
import pandas as pd

import lib

INST = ["CORN", "SOYBEAN", "WHEAT", "COFFEE", "COCOA", "SUGAR11"]
KEY = ["date", "instrument"]

log = pd.read_csv(f"{lib.ROOT}/outputs/decisions/decisions_B3.csv", parse_dates=["decision_date"])
log = log.rename(columns={"decision_date": "date"})[KEY + ["data_quality_status"]]
pred = pd.read_csv(f"{lib.ROOT}/outputs/predictions/pred_logit.csv", parse_dates=["date"])[KEY + ["p"]]
panel = pd.concat([pd.read_csv(f"{lib.ROOT}/outputs/panel/{i}.csv", parse_dates=["date"]).assign(instrument=i)
                   for i in INST])[KEY + ["y"]]
m = log.merge(pred, on=KEY, how="left", validate="1:1").merge(panel, on=KEY, how="left", validate="1:1")

scored, labelled = m.p.notna(), m.y.notna()
at_end = m.date > m.instrument.map(m[labelled].groupby("instrument").date.max())  # no label exists after this date
flag = m.data_quality_status
no_quote = flag.str.contains("no_quote|stale|hold", case=False)
rows = {
    "calendar records": m.date.notna(),
    "no score, flagged for review": ~scored & ~no_quote,
    "no score, no-quote day": ~scored & no_quote,
    "scored": scored,
    "scored, label not matured at the end of the data": scored & ~labelled & at_end,
    "scored, loss window contains a forced roll": scored & ~labelled & ~at_end,
    "evaluation sample": scored & labelled,
}
rows.update({f"status {s}": flag == s for s in flag.unique()})
rows.update({f"status {s}, in evaluation sample": (flag == s) & scored & labelled for s in flag.unique()})
out = pd.DataFrame({k: m[v].groupby("instrument").size().reindex(INST, fill_value=0) for k, v in rows.items()}).T
out["ALL"] = out.sum(axis=1)
assert (out.loc["scored"] == out.iloc[4:7].sum()).all() and (out.loc["calendar records"] == out.iloc[1:4].sum()).all()
out.to_csv(f"{lib.ROOT}/posthoc/outputs/sample_reconciliation.csv", index_label="step")
print(out.to_string())
