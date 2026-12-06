"""Unpack and summarize upgraded Kaggle GPU Job 1 & Job 2 results for the JCP paper."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path


def fmt_ms(d: dict[str, float]) -> str:
    return f"${d['mean']:.4f} \\pm {d['std']:.4f}$"


def main() -> None:
    dl_dir = Path("results/kaggle_jcp_upgrade")
    dl_dir.mkdir(parents=True, exist_ok=True)

    for zname in ["results_job1_burgers.zip", "results_job2_allencahn.zip"]:
        zpath = dl_dir / zname
        if zpath.exists():
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(dl_dir)
            print(f"[Unpacked] {zpath}")

    j1_path = dl_dir / "results" / "jcp_job1" / "summary_burgers.json"
    j2_path = dl_dir / "results" / "jcp_job2" / "summary_allencahn.json"

    if j1_path.exists():
        j1 = json.loads(j1_path.read_text(encoding="utf-8"))
        print("\n=== JOB 1: 3-SEED BURGERS (HYBRID ORTH + PARSEVAL + TRIANGULAR SG) ===")
        for item in j1["burgers"]:
            reg = item["regime"]
            pw = item["pi_wce_deeponet"]
            wn = item["wceno_baseline"]
            print(
                f"  [{reg}] PI-WCE: mean={fmt_ms(pw['rel_l2_mean'])}, "
                f"var={fmt_ms(pw['rel_l2_var'])}, W1={fmt_ms(pw['wasserstein_1'])}, "
                f"speedup={pw['speedup']['mean']:.1f}x"
            )
            print(
                f"  [{reg}] WCE-NO: mean={fmt_ms(wn['rel_l2_mean'])}, "
                f"var={fmt_ms(wn['rel_l2_var'])}, W1={fmt_ms(wn['wasserstein_1'])}"
            )
    else:
        print("\n[Pending] Job 1 summary_burgers.json not yet downloaded.")

    if j2_path.exists():
        j2 = json.loads(j2_path.read_text(encoding="utf-8"))
        print("\n=== JOB 2: 3-SEED ALLEN-CAHN (HYBRID ORTH + PARSEVAL + TRIANGULAR SG) ===")
        for item in j2["allen_cahn"]:
            reg = item["regime"]
            print(
                f"  [{reg}] PI-WCE: mean={fmt_ms(item['rel_l2_mean'])}, "
                f"var={fmt_ms(item['rel_l2_var'])}, W1={fmt_ms(item['wasserstein_1'])}, "
                f"speedup={item['speedup']['mean']:.1f}x"
            )
        print("\n=== KT CONVERGENCE & PARSEVAL ABLATION ===")
        kt_data = j2.get("kt_convergence_and_parseval_ablation", [])
        rows = kt_data if isinstance(kt_data, list) else kt_data.get("rows", [])
        for row in rows:
            print(" ", row)
    else:
        print("\n[Pending] Job 2 summary_allencahn.json not yet downloaded.")


if __name__ == "__main__":
    main()
