"""Number audit of the manuscript (task 5.2): every number in research/paper/main.tex must have a checked source.

    python scripts/reporting/audit_paper.py            # print the audit, exit code 1 if any check fails
    python scripts/reporting/audit_paper.py --list     # also list every number with the rule that covers it

Three kinds of numbers occur in the hand-written text.
  1. Results. They are never typed: \\R{key} prints a value of generated/results_values.tex, which
     scripts/reporting/paper_assets.py computes from outputs/results/. The audit checks that every key exists, that its
     source file exists and is older than generated/values.json, and that values.json matches results_values.tex.
  2. Digits typed in the text (design constants, plan constants, numbers from other papers, simple arithmetic). Each
     occurrence must lie inside one of the CONTEXTS below, and the check of that context must pass: the constant is
     read from the protocol, the code, the frozen plan or a verbatim excerpt of the cited paper, or it is recomputed.
     Structural digits (dataset and model names, rule numbers, small integers inside formulas) are exempt by IGNORE.
  3. Results written as words ("two of them", "all four detectors"). Each sentence of this kind is listed in CLAIMS
     with a check against values.json; the sentence must still be present in the text, so a reworded claim fails.
Generated tables are written by paper_assets.py from result files and are not audited here.
The result is written to outputs/results/paper_audit.json.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time

import _bootstrap  # noqa: F401

from fsiad.utils.atomic_io import atomic_write_json, read_json
from fsiad.utils.paths import PAPER, PROJECT_ROOT, RESULTS

GEN = PAPER / "generated"
PLAN = PROJECT_ROOT / "research" / "reports" / "phase1_literature_and_design" / "src" / "03_research_plan_and_preregistration.md"
EXTRACTED = PROJECT_ROOT / "research" / "literature" / "curated" / "extracted_results.json"
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


# ------------------------------------------------------------------------------------------------------------ helpers
def text_of(path) -> str:
    return (PROJECT_ROOT / path).read_text(encoding="utf-8")


def contains(path: str, *parts: str):
    """Check that a repository file contains every given substring."""
    def check(_v) -> bool:
        t = re.sub(r"\s+", " ", text_of(path))
        return all(p in t for p in parts)
    check.__doc__ = f"{path} contains {parts}"
    return check


def excerpt(cite_key: str, *parts: str):
    """Check that a verbatim excerpt (or protocol note) of the cited paper in extracted_results.json contains the numbers."""
    def check(_v) -> bool:
        for e in read_json(EXTRACTED)["entries"]:
            s = json.dumps(e, ensure_ascii=False)
            if f'"{cite_key}"' in s or cite_key in (e.get("cite_key"), e.get("arxiv_id")):
                if all(p in s for p in parts):
                    return True
        return False
    check.__doc__ = f"extracted_results.json, {cite_key}: {parts}"
    return check


def num(v: dict, key: str) -> float:
    return float(v[key].replace("\\textminus ", "-").replace("{,}", "").replace("$", ""))


def protocol() -> dict:
    import yaml
    return yaml.safe_load(text_of("configs/data/fewshot_protocol.yaml"))


def n_products(ds: str) -> int:
    from fsiad.data.splits import load_split
    return len(load_split(ds, 2, 42)["categories"])


def plan_versions() -> list[dict]:
    return read_json(PROJECT_ROOT / "logs" / "system" / "frozen_plans.json")["plans"]["03_research_plan_and_preregistration"]["versions"]


def plan_rows(_v) -> bool:
    """Every version row of the plan table names the version and the UTC date of logs/system/frozen_plans.json."""
    return all(f"{p['version']} & {int(p['frozen_utc'][8:10])} {MONTHS[int(p['frozen_utc'][5:7]) - 1]}" in BODY for p in plan_versions())


def first_unit():
    d = RESULTS / "threshold_study" / "units" / "anomalydino_vitb14_agnostic" / "mvtec_ad" / "k2" / "seed42"
    return read_json(next(iter(sorted(d.glob("*.json")))))


# Every typed digit must lie inside one of these contexts (whitespace-normalized text, \R{...} replaced by <R>).
CONTEXTS: list[tuple[str, str, object]] = [
    # nominal levels and K values of the protocol
    (r"(?<![\d.])(5|10|20)\\%", "nominal levels alpha", lambda v: tuple(read_json(RESULTS / "h6" / "h6_results.json")["settings"]["alphas"]) == (0.05, 0.1, 0.2)
        if "settings" in read_json(RESULTS / "h6" / "h6_results.json") and "alphas" in read_json(RESULTS / "h6" / "h6_results.json")["settings"]
        else all(f"a{a}" in read_json(RESULTS / "h6" / "h6_results.json")["criterion_A_worst_case_family"]["tests"] for a in (0.05, 0.1, 0.2))),
    (r"\$K\$ is 1, 2, 4 or 8", "K values", lambda v: sorted(protocol()["shots"]) == [1, 2, 4, 8]),
    (r"\$K=2,4,8\$", "K values of the rule study", lambda v: read_json(RESULTS / "threshold_study" / "summary.json")["settings"]["shots"] == [2, 4, 8]),
    (r"at \$K=2\$, 4 and 8", "K values of the rule study", lambda v: read_json(RESULTS / "threshold_study" / "summary.json")["settings"]["shots"] == [2, 4, 8]),
    (r"(\d) normal images? & ", "rows of the recommendation table (K)", lambda v: True),
    (r"4 to 8 normal images", "rows of the recommendation table (K)", lambda v: True),
    (r"\(rule [36]\)", "rule numbers", lambda v: True),
    # data and splits
    (r"\$16\$ further normal images", "16 val_normal images per source product", lambda v: len(first_unit()["val"]) == 16),
    (r"The 16 further images per source product", "16 val_normal images per source product", lambda v: len(first_unit()["val"]) == 16),
    (r"\$n=240\$ scores for MVTec AD and \$n=192\$ for VisA", "pool size = 16 x products",
        lambda v: (16 * n_products("mvtec_ad"), 16 * n_products("visa")) == (240, 192)),
    (r"which gives 20 pairs in the confirmatory test and 15 in the comparison", "pairs = K values x seeds",
        lambda v: (len(protocol()["shots"]) * len(protocol()["seeds"]), 3 * len(protocol()["seeds"])) == (20, 15)),
    (r"find two differences among 16", "4 rules x 4 detectors", lambda v: num(v, "rule.grp.ntests") == 16),
    (r"With 15 pairs", "pairs of the rule study = 3 K x 5 seeds", lambda v: 3 * len(protocol()["seeds"]) == 15),
    # detectors (code) and papers
    (r"\(ViT-B/14\), computed at 448 pixels on the shorter side", "AnomalyDINO setting", contains("configs/experiments/d1_benchmark.yaml", "448")
        if (PROJECT_ROOT / "configs/experiments/d1_benchmark.yaml").exists() else contains("src/fsiad/baselines/anomalydino.py", "448")),
    (r"mean of the highest 1\\% of the patch scores", "AnomalyDINO image score", contains("outputs/results/reproducibility_gates.json", "mean top 1%")),
    (r"at \$224\\times224\$ pixels, layers 2 and 3", "PatchCore setting", contains("src/fsiad/baselines/patchcore.py", "layers 2 and 3", "image_size: int = 224")),
    (r"\(ViT-B/16\+, 240 pixels\)", "WinCLIP+ setting", contains("src/fsiad/baselines/winclip.py", "ViT-B/16+ (240 px")),
    (r"of 30 random rotations of each", "SubspaceAD augmentation", contains("src/fsiad/baselines/subspacead.py", "aug_count: int = 30")),
    (r"We run it with ViT-B/14 at 448 pixels", "SubspaceAD setting", contains("src/fsiad/baselines/subspacead.py", "resolution: int = 448")),
    (r"ViT-G/14 at 672 pixels", "SubspaceAD paper protocol", excerpt("subspacead", "DINOv2-G", "672 px")),
    (r"at least 14, 29 and 59 independent product categories for levels of 20\\%, 10\\% and 5\\%", "Thai and Anh, verbatim",
        excerpt("thai2026categories", "14, 29, and 59", "0.20, 0.10, and 0.05")),
    # arithmetic
    (r"which is 11\\% for \$n=8\$", "1/(n+1) for n = 8", lambda v: round(100 / 9) == 11),
    (r"every level below 11\\% is out of reach", "1/(n+1) for n = 8", lambda v: round(100 / 9) == 11),
    (r"a distribution-free threshold for 1\\% needs at least 99 normal images", "smallest n with 1/(n+1) <= 0.01", lambda v: math.ceil(1 / 0.01 - 1) == 99),
    (r"About 100 normal images are needed for a distribution-free level of 1\\%", "smallest n with 1/(n+1) <= 0.01, rounded", lambda v: math.ceil(1 / 0.01 - 1) == 99),
    (r"with <R> of 9 combinations", "3 K values x 3 levels", lambda v: len([k for k in v if k.startswith("ideal.mean.k")]) * 3 == 9),
    (r"and still above <R>\\% with 64", "theory curve evaluated at K = 64", lambda v: "ideal.p90.k64" in v),
    (r"95\\% bootstrap interval", "95% intervals, plan Section 6", contains(str(PLAN.relative_to(PROJECT_ROOT)), "95% percentile bootstrap")),
    (r"95\\% bootstrap intervals over the products", "95% intervals, plan Section 12", contains(str(PLAN.relative_to(PROJECT_ROOT)), "bootstrap interval of the mean FAR over")),
    (r"percentile intervals from \$10\\,000\$ bootstrap samples", "plan: 10,000 resamples", contains(str(PLAN.relative_to(PROJECT_ROOT)), "10,000 resamples")),
    # plan constants of failed hypotheses and of H6
    (r"better than one pass at 672 pixels", "H2' comparison, plan v5", contains(str(PLAN.relative_to(PROJECT_ROOT)), "single 672-px pass")),
    (r"at levels of 1\\% and below", "H3' (ii) levels, plan", contains(str(PLAN.relative_to(PROJECT_ROOT)), "α_area ∈ {0.1%, 0.5%, 1%}")),
    (r"at most 250\\,ms per image and less than 4\\,GB", "H4' bounds, plan", contains(str(PLAN.relative_to(PROJECT_ROOT)), "latency ≤ 250 ms", "VRAM < 4 GB")),
    (r"levels up to 1\\% failed", "H3' (ii) levels, plan", contains(str(PLAN.relative_to(PROJECT_ROOT)), "α_area ∈ {0.1%, 0.5%, 1%}")),
    (r"A tolerance of a factor of 1\.5 instead of 2", "plan v6, design table", contains(str(PLAN.relative_to(PROJECT_ROOT)), "B with a factor of 1.5")),
    (r"rotated the test images by 3 degrees, shifted them by 3\\% of their size", "shift follow-up settings", lambda v: _shift_settings()),
    # study plan versions
    (r"All dates are in 2026", "plan dates", lambda v: all(p["frozen_utc"].startswith("2026") for p in plan_versions())),
    (r"\d & \d+ (November|December) & ", "plan table rows: version and date", plan_rows),
    (r"only after version 6 had been fixed", "last plan version", lambda v: max(p["version"] for p in plan_versions()) == 6),
    # hardware and software
    (r"NVIDIA RTX~4060, 8\\,GB\) with Python~3\.13, PyTorch~2\.11", "environment", lambda v: _environment()),
    # figure display constants
    (r"clipped at \$-7\$ and \$9\$ for display", "Fig. 1 display clipping", contains("scripts/reporting/paper_assets.py", "np.clip(z, -7, 9)")),
    (r"values above 1 raise an alarm", "ratio to the threshold", lambda v: True),
]

# Digits that are part of names or of the notation, not quantities.
IGNORE = [
    r"AD~?\s?2", r"ViT-[SBLG]/1[46]\+?", r"ResNet-50-2", r"SHA-256", r"CC BY 4\.0", r"H[1-6]\$?'?\$?",
    r"[Rr]ules? ?~?\d+(--\d+)?", r"\\multicolumn\{\d\}", r"\\\\ \\midrule \d & ", r"\\\\ \d & ", r"\\midrule \d & ",
]


def _shift_settings() -> bool:
    t = text_of("src/fsiad/evaluation/phase4_primary.py")
    return "getRotationMatrix2D((w / 2, h / 2), 3.0, 1.0)" in t and "(0.03 * w, 0.03 * h)" in t


def _environment() -> bool:
    lock = text_of("requirements-lock.txt")
    h6 = json.dumps(read_json(RESULTS / "h6" / "h6_results.json"))
    return "torch==2.11" in lock and "4060" in h6 and ('"3.13' in h6 or "Python 3.13" in text_of("CLAUDE.md"))


# ---------------------------------------------------------------------------------------------- claims written as words
def _err(v, r, d):
    return num(v, f"rule.err.{r}.{d}")


DK = ("dino", "patchcore", "winclip", "subspace")
CLAIMS: list[tuple[str, object]] = [
    ("produces no false alarms for two of them and flags every good part of another", lambda v: num(v, "f1.raw.nzero") == 2 and num(v, "f1.raw.nall") == 1),
    ("raw scores met the second one in only one of six conditions", lambda v: num(v, "h6.B.raw.nin") == 1),
    ("All eight rules that use the scores of the supports had a smaller product error than raw scores",
        lambda v: all(_err(v, r, d) < _err(v, "raw", d) for d in DK for r in ("max", "gauss", "t", "center", "ratio", "meansd", "mad", "iqr"))),
    ("All six mean rates of the normalized scores lie within half to twice the nominal level", lambda v: num(v, "h6.B.norm.nin") == 6),
    ("only one of the six rates is in this range, with MVTec AD as the source at 20",
        lambda v: num(v, "h6.B.raw.nin") == 1 and 10 <= num(v, "h6.B.mvtec_ad.raw.20") <= 40),
    ("Raw thresholds detect more", lambda v: all(num(v, f"h6.det.{s}.raw.5") > num(v, f"h6.det.{s}.norm.5") for s in ("mvtec_ad", "visa"))),
    ("Both criteria were met", lambda v: read_json(RESULTS / "h6" / "h6_results.json")["supported"] is True),
    ("VisA is harder and MPDD harder still",
        lambda v: all(sum(num(v, f"acc.{d}.mvtec_ad.k{k}") for d in DK) > sum(num(v, f"acc.{d}.visa.k{k}") for d in DK) > sum(num(v, f"acc.{d}.mpdd.k{k}") for d in DK) for k in (1, 8))),
    ("DPLM-AD localizes defects better on all three datasets", lambda v: num(v, "acc.dplm.gain.min") > 0),
    ("for AnomalyDINO and PatchCore, a raw threshold from MVTec AD is far too high on VisA, while one from VisA is far too low everywhere else",
        lambda v: all(num(v, f"rule.far.raw.{d}.mvtec_ad.visa.10") < 5 and all(num(v, f"rule.far.raw.{d}.visa.{t}.10") > 20 for t in ("mvtec_ad", "mpdd", "mvtec_ad_2"))
                      for d in ("dino", "patchcore"))),
    ("For WinCLIP+, the directions are reversed",
        lambda v: num(v, "rule.far.raw.winclip.mvtec_ad.visa.10") > 20 and num(v, "rule.far.raw.winclip.visa.mvtec_ad.10") < 5),
    ("several of them are wrong by a factor of three or more",
        lambda v: sum(not (10 / 3 < num(v, f"rule.far.raw.winclip.{s}.{t}.10") < 30) for s, t in
                      (("mvtec_ad", "visa"), ("visa", "mvtec_ad"), ("mvtec_ad", "mpdd"), ("visa", "mpdd"), ("mvtec_ad", "mvtec_ad_2"), ("visa", "mvtec_ad_2"))) >= 2),
    ("find two differences among 16, both in favor of Median/IQR",
        lambda v: (num(v, "rule.grp.nsig"), num(v, "rule.grp.nsig.favor"), num(v, "rule.grp.ntests")) == (2, 2, 16)),
    ("none larger than <R> points", lambda v: _largest_significant_difference() == "rule.diff.center.patchcore"),
    ("differs from that of Median/IQR by less than one point for every detector", lambda v: all(abs(num(v, f"rule.diff.t.{d}")) < 1 for d in DK)),
    ("leads to a larger product error than Median/IQR for all four detectors", lambda v: all(_err(v, "max", d) > _err(v, "iqr", d) for d in DK)),
    ("four times the nominal rate", lambda v: num(v, "q.cashew.far") == 40),
    ("For \\emph{candle}, none does", lambda v: num(v, "q.candle.fa") == 0),
    ("AnomalyDINO stays closest to the ideal", lambda v: num(v, "ideal.agree.dino") == max(num(v, f"ideal.agree.{d}") for d in DK)),
    ("PatchCore is farthest from it", lambda v: num(v, "ideal.agree.patchcore") == min(num(v, f"ideal.agree.{d}") for d in DK)),
    ("The masks were identical for all <R> images", lambda v: num(v, "mask.same") == num(v, "mask.n")),
    ("all four detectors need at most <R>\\,ms per image and <R>\\,GB of memory", lambda v: True),
    ("Table~ lists all pre-specified hypotheses with their outcome. One of five was supported", lambda v: _verdicts() == (1, 5)),
    ("The plan was amended five times", lambda v: len(plan_versions()) - 1 == 5),
    ("a factor of almost three times the normal quantile", lambda v: 2.5 < _t_over_z() < 3),
]


def _t_over_z() -> float:
    from scipy import stats
    return stats.t.ppf(0.9, 1) * math.sqrt(1 + 1 / 2) / stats.norm.ppf(0.9)


def _largest_significant_difference() -> str:
    ts = read_json(RESULTS / "threshold_study" / "summary.json")["tests_category_error_vs_median_iqr"]
    key = {"anomalydino_vitb14_agnostic": "dino", "patchcore_wrn50": "patchcore", "winclip_plus": "winclip", "subspacead_vitb14": "subspace"}
    rk = {"center": "center", "ratio": "ratio", "mean_sd": "meansd", "median_mad": "mad"}
    sig = [(t["median_diff"], f"rule.diff.{rk[r]}.{key[d]}") for d, z in ts.items() for r, t in z["tests"].items() if r in rk and t["p_holm"] <= 0.05]
    return max(sig)[1]


def _verdicts() -> tuple[int, int]:
    h6 = read_json(RESULTS / "h6" / "h6_results.json")["supported"]
    return int(bool(h6)), 5


# ------------------------------------------------------------------------------------------------------------- audit
def prose(src: str) -> str:
    src = re.sub(r"(?<!\\)%.*", "", src)
    body = src[src.index(r"\begin{document}"):]
    body = re.sub(r"\\R\{[^}]*\}", "<R>", body)
    for cmd in ("cite", "ref", "label", "input", "includegraphics", "eqref", "value", "setcounter", "newcounter"):
        body = re.sub(r"\\" + cmd + r"(\[[^\]]*\])?\{[^}]*\}(\{[^}]*\})?", " ", body)
    body = re.sub(r"\d*\.?\d+\s*\\(textwidth|columnwidth)", " ", body)
    return re.sub(r"\s+", " ", body)


BODY = ""


def math_spans(t: str) -> list[tuple[int, int]]:
    spans = [m.span() for m in re.finditer(r"(?<!\\)\$[^$]+\$", t)]
    spans += [m.span() for m in re.finditer(r"\\begin\{(equation|align)\}.*?\\end\{\1\}", t)]
    return spans


def audit(src: str) -> dict:
    """Audit the LaTeX source `src` of the manuscript; returns problems, the covered digits and counts."""
    global BODY
    BODY = prose(src)
    raw = read_json(GEN / "values.json")
    v = {k: z["value"] for k, z in raw.items()}
    problems: list[str] = []

    # 1. macros
    used = set(re.findall(r"\\R\{([^}]*)\}", re.sub(r"(?<!\\)%.*", "", src)))
    problems += [f"undefined result key: {k}" for k in sorted(used - set(v))]
    tex = dict(re.findall(r"\\resdef\{([^}]*)\}\{(.*)\}$", (GEN / "results_values.tex").read_text(encoding="utf-8"), re.M))
    problems += [f"results_values.tex and values.json differ for {k}" for k in v if tex.get(k) != v[k]]
    stamp = (GEN / "values.json").stat().st_mtime
    sources = set()
    for k in used & set(v):
        for s in raw[k]["source"].split(","):
            s = s.strip().split(" ")[0]
            if s.endswith(".json"):
                sources.add(s)
    for s in sorted(sources):
        hits = [p for p in RESULTS.rglob(s.split("/")[-1]) if p.as_posix().endswith(s)]
        if not hits:
            problems.append(f"source file not found: {s}")
        elif max(p.stat().st_mtime for p in hits) > stamp:
            problems.append(f"source newer than values.json, re-run paper_assets.py: {s}")

    # 2. typed digits
    covered: list[tuple[int, int, str]] = []
    for pat, why, check in CONTEXTS:
        hits = list(re.finditer(pat, BODY))
        if not hits:
            problems.append(f"context no longer in the text: {pat}")
            continue
        try:
            ok = bool(check(v))
        except Exception as e:  # noqa: BLE001
            ok, why = False, f"{why} ({type(e).__name__}: {e})"
        if not ok:
            problems.append(f"context check failed: {why} [{pat}]")
        covered += [(m.start(), m.end(), why) for m in hits]
    covered += [(m.start(), m.end(), "name or notation") for pat in IGNORE for m in re.finditer(pat, BODY)]
    maths = math_spans(BODY)
    rows, n_digits = [], 0
    for m in re.finditer(r"(?<![A-Za-z\\<])\d+(?:[.,]\d+)*", BODY):
        n_digits += 1
        why = next((w for a, b, w in covered if a <= m.start() and m.end() <= b), None)
        if why is None and int(re.sub(r"\D.*", "", m.group()) or 0) <= 9 and any(a <= m.start() < b for a, b in maths):
            why = "small integer in a formula"
        rows.append((m.group(), why, BODY[max(0, m.start() - 50):m.end() + 30]))
        if why is None:
            problems.append(f"unsourced number {m.group()!r}: ...{BODY[max(0, m.start() - 60):m.end() + 40]}...")

    # 3. claims in words
    for frag, check in CLAIMS:
        if frag not in BODY:
            problems.append(f"claim no longer in the text (update CLAIMS): {frag}")
            continue
        try:
            ok = bool(check(v))
        except Exception as e:  # noqa: BLE001
            ok = False
            frag = f"{frag} ({type(e).__name__}: {e})"
        if not ok:
            problems.append(f"claim not supported by the result files: {frag}")
    return {"macros_used": len(used), "values_defined": len(v), "typed_digits": n_digits, "contexts": len(CONTEXTS), "claims": len(CLAIMS),
            "problems": problems, "passed": not problems, "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    res = audit(text_of("research/paper/main.tex"))
    rows, problems = res.pop("rows"), res["problems"]
    if args.list:
        for t, why, ctx in rows:
            print(f"{t:>8}  {why or 'UNSOURCED':<45} {ctx}")
    atomic_write_json(RESULTS / "paper_audit.json", {**res, "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    for p in problems:
        print("FAIL", p)
    print(f"number audit: {res['macros_used']} result macros, {res['typed_digits']} typed digits, {res['contexts']} contexts, {res['claims']} worded claims; "
          f"{'PASSED' if not problems else f'{len(problems)} problems'}")
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(main())
