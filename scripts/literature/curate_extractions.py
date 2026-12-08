"""Transcribe few-shot result rows and key claims from mined OA full texts into
research/literature/curated/extracted_results.json, with verbatim excerpts.

Table rows are parsed by regex from the whitespace-normalized page text, so every
number is copied mechanically, never typed by hand. Facts are verbatim excerpts.
Both are re-verified against the page text by tests/test_literature.py.
"""
from __future__ import annotations

import re

import _bootstrap  # noqa: F401

from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import LIT_CURATED, LIT_FULLTEXT

FT = LIT_FULLTEXT
OUT = LIT_CURATED / "extracted_results.json"
VAL = r"(?:\d+\.\d±\d+\.\d∗?|\d+\.\d±|/)"


def ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------- table specifications
# (arxiv_id, cite_key, page, table, dataset, method label as printed, shots in row order, columns, note)
ADINO_COLS = ["image_auroc", "image_f1_max", "image_ap", "pixel_auroc", "pixel_f1_max", "aupro"]
ADINO_NOTE = ("Reported in AnomalyDINO Tables 2-3: reference samples are the first/second/third k training images (3 runs); "
              "rows marked with a dagger are copied there from WinCLIP; an asterisk marks a WinCLIP re-implementation.")
TABLES = []
for _page, _table, _ds in ((6, "Table 2", "mvtec_ad"), (7, "Table 3", "visa")):
    for _m, _shots in (("AnomalyDINO-S (448)", [1, 2, 4, 8, 16]), ("AnomalyDINO-S (672)", [1, 2, 4, 8, 16]),
                       ("PatchCore†", [1, 2, 4]), ("WinCLIP+", [1, 2, 4, 8, 16]), ("APRIL-GAN", [1, 2, 4, 8, 16])):
        TABLES.append(("2405.14529", "damm2025anomalydino", _page, _table, _ds, _m, _shots, ADINO_COLS, ADINO_NOTE))

# Generic specs: (arxiv_id, cite_key, page, table, row label regex, row labels in order, value regex, column codes, note)
# Column codes are "<dataset>|<k>|<metric>"; "{row}" is replaced by the row label (shot count or dataset).
PM = r"\d+\.\d ± \d+\.\d"   # "97.1 ± 0.9"
PT = r"\d+\.\d±\d+\.\d"     # "97.4±0.4"
PN = r"\d+\.\d"               # "96.1"
MV4 = ["image_auroc", "image_ap", "pixel_auroc", "aupro"]
GENERIC = [
    ("2602.23013", "subspacead", 6, "Table 1", r"SubspaceAD \(ours\)", ["1", "2", "4"], PM,
     [f"mvtec_ad|{{row}}|{m}" for m in MV4] + [f"visa|{{row}}|{m}" for m in MV4],
     "SubspaceAD (DINOv2-G, layers 22-28 averaged, 672 px), mean ± std over 5 seeds as reported by the authors."),
    ("2504.11895", "visionad", 7, "Table 1", r"VisionAD \(ours\) -", ["1", "2", "4"], PT,
     [f"mvtec_ad|{{row}}|{m}" for m in MV4] + [f"visa|{{row}}|{m}" for m in MV4],
     "VisionAD (DINOv2-R ViT-B/14, support and query augmentation), mean ± std over 5 random seeds as reported."),
    ("2610.32964", "flownomaly", 6, "Table 1", r"Flownomaly", ["1", "2"], PT,
     [f"mvtec_ad|{{row}}|{m}" for m in ("image_auroc", "image_ap", "image_f1_max", "pixel_auroc", "aupro", "pixel_f1_max")]
     + [f"visa|{{row}}|{m}" for m in ("image_auroc", "image_ap", "image_f1_max", "pixel_auroc", "aupro", "pixel_f1_max")],
     "Flownomaly (conditional flow matching on frozen DINOv2 tokens), mean ± std over 3 seeds as reported (rows on page 6)."),
    ("2510.01934", "foundad", 6, "Table 2", r"FOUNDAD \(Ours\) ✓", ["1", "2", "4"], PN,
     [f"mvtec_ad|{{row}}|{m}" for m in MV4] + [f"visa|{{row}}|{m}" for m in MV4],
     "FoundAD (learned projection onto the natural-image manifold; multi-class-one-model setting) as reported."),
    ("2510.13643", "advrobust", 11, "Table 1", r"Clean", ["mvtec_ad", "visa", "mpdd"], PM,
     ["{row}|1|image_auroc", "{row}|2|image_auroc", "{row}|4|image_auroc", "{row}|8|image_auroc"],
     "Clean (non-attacked) image AUROC of the DINOv2 k-NN memory-bank detector studied in the adversarial-robustness paper; 3 seeds."),
]


# (arxiv_id, cite_key, page, fact_id, verbatim excerpt as it appears after whitespace normalization)
FACTS = [
    ("2610.00236", "thai2026categories", 1, "category_count_bound", "requires at least 14, 29, and 59 independent and identically distributed (iid) category draws at 𝛼= 0.20, 0.10, and 0.05"),
    ("2405.14529", "damm2025anomalydino", 16, "rotation_screw", "the detection AUROC can be boosted from 65.6% to 89.2% in the 1-shot setting"),
    ("2405.14529", "damm2025anomalydino", 16, "rotation_hurts", "namely ‘PCB1/2/3’ and ‘Macaroni1’ (all VisA), and to a small extent also ‘Transistor’ (MVTec-AD)"),
    ("2405.14529", "damm2025anomalydino", 5, "masking_failure", "Frequently, such failure cases occur for close-up shots, where the objects of inter- est account for ≳50% of patches"),
    ("2405.14529", "damm2025anomalydino", 6, "protocol_first_k", "we simply set Xref to the first k, second k and third k train samples for the three different runs, respectively"),
    ("2405.14529", "damm2025anomalydino", 14, "cable_swap_chance", "ing a detection AUROC of 50.2% (± 4.9%)"),
    ("2405.14529", "damm2025anomalydino", 4, "single_layer_claim", "making it unnecessary to think of which rep- resentations/layers to use and how to aggregate them"),
    ("2405.14529", "damm2025anomalydino", 4, "aggregation_top1pct", "we define q as the aver- age distance of the 1% most anomalous patches"),
    ("2405.14529", "damm2025anomalydino", 18, "masking_future_work", "We leave fur- ther improvements and the exploration of more advanced masking techniques for future work"),
    ("2405.14529", "damm2025anomalydino", 12, "reference_sensitivity", "The results crucially depend on the chosen reference image(s)"),
    ("2405.14529", "damm2025anomalydino", 7, "resolution_visa", "We attribute this fact to smaller anomalous regions (for which smaller effective patch sizes are beneficial) and more complex scenes (compared to MVTec-AD)"),
    ("2405.14529", "damm2025anomalydino", 6, "f1max_optimal_threshold", "the F1-score at the opti- mal threshold (F1-max)"),
    ("2602.23013", "subspacead", 3, "subspacead_backbone", "Tokens are extracted from a set of layers L (layers 22–28 in DINOv2-G)"),
    ("2504.11895", "visionad", 6, "visionad_registers", "we use the ViT-Base/14 (patch size = 14) pre-trained by DINOv2-R [7] as our image encoder"),
    ("2611.32424", "localsubspacead", 6, "localsub_backbones", "DINOv2: ViT-g/14 with registers"),
    ("2611.32424", "localsubspacead", 6, "localsub_adino_rerun", "AnomalyDINO 95.77±0.93 54.92±1.16 91.38±0.36 88.44±1.44"),
    ("2611.35541", "dplmad", 1, "dplm_positional", "a positional subspace of only 32 dimensions accounts for 81.2% of the centered feature variance"),
    ("2611.35541", "dplmad", 1, "dplm_speed", "outperforms SubspaceAD with DINOv2-G in composite performance while achieving 3.93 times the inference speed"),
    ("2608.22082", "contaminationaware", 1, "contamination_rates", "naive additional references contain 9.46% anomalous patches; the proposed trim rejects 78.1% of them and reduces residual contamination to 2.59%"),
    ("2610.00236", "certlimits", 1, "certification_far", "empirical FAR reaches 0.341 on Gaussian-corrupted MVTec at"),
    ("2510.13643", "advrobust", 1, "adv_patchshift", "PatchShift (PS) applies random pixel shifts"),
    ("2412.03342", "univad", 6, "univad_1shot", "Image-level (AUC) MVTec-AD 84.0 94.1 93.1 57.3 70.3 75.2 97.8 VisA 74.8 87.4 83.8 53.9 61.3 69.0 93.5"),
    ("2506.21398", "fastref", 10, "fastref_visa_patchcore", "PatchCore (CVPR’22) × 71.0 96.1 70.9 91.2 ✓ 78.3 97.1 75.9 96.3"),
    ("2607.23924", "duoad", 7, "duoad_sca", "SCA selects rotation and flipping from unlabeled target data based on [CLS] token seman- tic consistency"),
    ("2610.32964", "flownomaly", 6, "flownomaly_anoco_1shot", "ANoCo [29] 97.9 99.1 96.9 97.7 95.4 64.9 92.7 93.3 88.8 98.7 94.9 51.9"),
]


def load_pages(aid: str) -> list[str]:
    return [ws(p) for p in read_json(FT / f"{aid}.pages.json")["pages"]]


def main() -> None:
    log = get_logger("curate_extractions")
    prev = read_json(OUT, default={"entries": []})
    extra = [e for e in prev["entries"] if e.get("source") == "manual-verified"]  # rows added by other curation passes
    entries, cache = [], {}
    for aid, key, page, table, ds, method, shots, cols, note in TABLES:
        pages = cache.setdefault(aid, load_pages(aid))
        ms = list(re.finditer(re.escape(method) + rf"((?: {VAL}){{{len(cols)}}})", pages[page - 1]))
        if len(ms) != len(shots):
            raise SystemExit(f"{aid} p{page} {method}: expected {len(shots)} rows, found {len(ms)}")
        for k, m in zip(shots, ms):
            metrics = {}
            for c, v in zip(cols, m.group(1).split()):
                if v == "/":
                    continue
                mu, sd = v.replace("∗", "").split("±")
                metrics[c] = {"mean": float(mu), "std": float(sd) if sd else None}
            entries.append({"arxiv_id": aid, "cite_key": key, "page": page, "table": table, "dataset": ds, "method": method,
                            "k_shot": k, "metrics_pct": metrics, "protocol_note": note, "excerpts": [ws(m.group(0))],
                            "source": "regex-table"})
    for aid, key, page, table, label, rows, val, cols, note in GENERIC:
        pages = cache.setdefault(aid, load_pages(aid))
        text = pages[page - 1]
        start = max(text.find(table + ":"), text.find(table + "."), 0)  # search only after the named table caption
        ms = list(re.finditer(label + rf"((?: ?{val}){{{len(cols)}}})", text[start:]))
        if len(ms) < len(rows):
            raise SystemExit(f"{aid} p{page} {label}: expected {len(rows)} rows, found {len(ms)}")
        for row, m in zip(rows, ms):
            vals = re.findall(val, m.group(1))
            metrics: dict = {}
            for code, v in zip(cols, vals):
                ds, k, met = code.replace("{row}", row).split("|")
                parts = [x.strip() for x in v.split("±")]
                metrics.setdefault(ds, {}).setdefault(k, {})[met] = {"mean": float(parts[0]),
                                                                      "std": float(parts[1]) if len(parts) > 1 else None}
            entries.append({"arxiv_id": aid, "cite_key": key, "page": page, "table": table, "row_label": row,
                            "metrics_pct_nested": metrics, "protocol_note": note, "excerpts": [ws(m.group(0))],
                            "source": "regex-table"})
    for aid, key, page, fid, ex in FACTS:
        pages = cache.setdefault(aid, load_pages(aid))
        if ws(ex) not in pages[page - 1]:
            raise SystemExit(f"fact {fid}: excerpt not found on {aid} p{page}")
        entries.append({"arxiv_id": aid, "cite_key": key, "page": page, "fact_id": fid, "excerpts": [ex], "source": "verbatim-fact"})
    atomic_write_json(OUT, {"description": __doc__.strip(), "entries": entries + extra})
    log.info(f"curated {len(entries) + len(extra)} entries ({len(TABLES)} table specs, {len(FACTS)} facts)")


if __name__ == "__main__":
    main()
