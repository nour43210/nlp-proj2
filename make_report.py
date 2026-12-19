"""Fills report/REPORT_TEMPLATE.md with the REAL numbers found in results/ and writes report/REPORT.md.
No number is ever typed by hand: run notebooks 00-04 first, then `python report/make_report.py`."""
import re, sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import pandas as pd
from src.config import CFG

NAMES = {"gru": "Model 1: GRU seq2seq + attention", "transformer": "Model 2: Transformer (scratch)", "mt5": "Model 3: mT5-small (fine-tuned)"}
R = {k: json.load(open(CFG.res_dir / f"{k}.json", encoding="utf-8")) for k in NAMES if (CFG.res_dir / f"{k}.json").exists()}


def md_table(df, index=True):
    df = df.reset_index().rename(columns={"index": "Model"}) if index else df
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(rows)


def csv_table(name, **kw):
    p = CFG.res_dir / name
    return md_table(pd.read_csv(p), index=False) if p.exists() else f"*(missing {name}: run the notebooks)*"


def metric_table(strategy, lang="overall", cols=("bleu", "chrf", "rouge_l", "distinct_1", "distinct_2", "unique_reply_ratio",
                                                  "top10_reply_share", "repetition_rate", "language_match", "avg_len_words")):
    return md_table(pd.DataFrame({NAMES[k]: {c: R[k]["metrics"][strategy][lang][c] for c in cols} for k in R}).T.round(3))


def efficiency():
    return md_table(pd.DataFrame({NAMES[k]: dict(params_M=R[k]["params"] / 1e6, train_time_min=R[k]["train_time_s"] / 60,
            epochs_run=R[k]["epochs_run"], best_epoch=R[k]["best_epoch"], peak_gpu_mem_MB=R[k]["peak_gpu_mem_mb"],
            best_val_loss=R[k]["best_val_loss"], test_ppl=R[k]["test_ppl"],
            greedy_s_per_reply=R[k]["metrics"]["greedy"]["latency_s_per_reply"],
            beam_s_per_reply=R[k]["metrics"]["beam"]["latency_s_per_reply"]) for k in R}).T.round(3))


def hparams():
    out = []
    for k in R:
        h = {a: b for a, b in R[k].get("hparams", {}).items()}
        out.append(f"**{NAMES[k]}**: " + ", ".join(f"`{a}={b}`" for a, b in h.items()))
    return "\n\n".join(out)


def facts():
    if not R: return ""
    L = []
    for m in ("bleu", "chrf", "rouge_l", "distinct_2", "language_match"):
        b = max(R, key=lambda k: R[k]["metrics"]["beam"]["overall"][m])
        L.append(f"- Best **{m}** (beam): {NAMES[b]} ({R[b]['metrics']['beam']['overall'][m]:.3f}).")
    L.append(f"- Fastest to train: {NAMES[min(R, key=lambda k: R[k]['train_time_s'])]}; smallest: {NAMES[min(R, key=lambda k: R[k]['params'])]}.")
    return "\n".join(L)


def human():
    f = ROOT / "human_eval" / "human_eval_filled.csv"
    if not f.exists(): return "*(human evaluation not yet filled in)*"
    from src.human_eval import aggregate
    return md_table(aggregate(f, ROOT / "human_eval" / "human_eval_key.csv"))


def dataset_table():
    p, q = CFG.data_dir / "split_info.json", CFG.res_dir / "data_quality_report.csv"
    s = json.load(open(p))["sizes"] if p.exists() else {}
    t = md_table(pd.DataFrame(s).T) if s else ""
    return (csv_table("data_quality_report.csv") + "\n\nPairs per split and language:\n\n" + t) if q.exists() else "*(run notebook 00)*"


FILL = {"TABLE_DATASET": dataset_table, "TABLE_FILTER": lambda: csv_table("data_filter_stats.csv"),
        "TABLE_TOKENIZATION": lambda: csv_table("tokenization_comparison.csv"),
        "TABLE_HP_GRU": lambda: csv_table("hparam_gru.csv"), "TABLE_HP_TR": lambda: csv_table("hparam_transformer.csv"),
        "TABLE_HP_MT5": lambda: csv_table("hparam_mt5.csv"), "HPARAMS_FINAL": hparams,
        "TABLE_BEAM": lambda: metric_table("beam"), "TABLE_GREEDY": lambda: metric_table("greedy"),
        "TABLE_SAMPLE": lambda: metric_table("sample"), "TABLE_EN": lambda: metric_table("beam", "en"),
        "TABLE_AR": lambda: metric_table("beam", "ar"), "TABLE_EFFICIENCY": efficiency, "FACTS": facts, "HUMAN_EVAL": human}

if __name__ == "__main__":
    tpl = (ROOT / "report" / "REPORT_TEMPLATE.md").read_text(encoding="utf-8")
    out = re.sub(r"\{\{(\w+)\}\}", lambda m: FILL[m.group(1)]() if m.group(1) in FILL else m.group(0), tpl)
    (ROOT / "report" / "REPORT.md").write_text(out, encoding="utf-8")
    left = sorted(set(re.findall(r"\[TEAM:[^\]]*\]", out)))
    print(f"wrote report/REPORT.md | {len(left)} distinct [TEAM: ...] items still need your own text")
