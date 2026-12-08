"""Final-evaluation entry point for the photo figure of the paper. VisA only, because its license (CC BY 4.0) permits reproduction.

Selection is automatic and was fixed before any image was looked at:
  products  first category in alphabetical order of each of the three VisA groups (multiple instances, complex structure, single instance);
  setting   AnomalyDINO ViT-B/14, K = 4, seed 42 (the first seed), threshold of the t limit at the 10% nominal level;
  images    from the stored scores of the threshold study: the normal and the defective test image with the median score, the normal image
            with the highest score and the defective image with the lowest score.
The patch-score map of each selected image is computed again; its image score must equal the stored one.
Output: outputs/results/paper_qualitative/{cases.json, *.jpg, *.npy}
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from ..data.splits import load_split
from ..metrics.threshold_rules import support_threshold
from ..utils.atomic_io import atomic_write, atomic_write_json, read_json
from ..utils.config import load_config
from ..utils.paths import PROJECT_ROOT, RESULTS, rel
from ..utils.seeding import environment_fingerprint, seed_everything
from .baseline_runner import load_rgb, load_test_category
from .threshold_study import DETECTORS, unit_path

OUT = RESULTS / "paper_qualitative"
DET, DS, K, SEED, ALPHA = "anomalydino_vitb14_agnostic", "visa", 4, 42, 0.10
HEIGHT = 480


def _small(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, (round(img.shape[1] * HEIGHT / img.shape[0]), HEIGHT), interpolation=cv2.INTER_AREA)


def _jpg(img: np.ndarray, name: str) -> str:
    buf = cv2.imencode(".jpg", cv2.cvtColor(_small(img), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    atomic_write(OUT / name, lambda fh: fh.write(buf), mode="wb", encoding=None)
    return rel(OUT / name)


@torch.inference_mode()
def run(log) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    groups = load_config(PROJECT_ROOT / "configs" / "data" / "datasets.yaml")[DS]["categories"]
    m = DETECTORS[DET]()
    m.dataset = DS
    cases = []
    for group, cats in groups.items():
        cat = sorted(cats)[0]
        u = read_json(unit_path(DET, DS, K, SEED, cat))
        thr = support_threshold("support_t", u["ref"], ALPHA)
        test = load_test_category(DS, cat)
        y = np.array(test["labels"])
        idx = {0: np.flatnonzero(y == 0), 1: np.flatnonzero(y == 1)}
        sc = {0: np.array(u["normal"]), 1: np.array(u["anomalous"])}
        order = {c: np.argsort(sc[c], kind="stable") for c in (0, 1)}
        pick = [("typical_normal", 0, order[0][len(order[0]) // 2]), ("typical_defect", 1, order[1][len(order[1]) // 2]),
                ("highest_normal", 0, order[0][-1]), ("lowest_defect", 1, order[1][0])]
        seed_everything(SEED)
        sup = load_split(DS, K, SEED)["categories"][cat]["support"]
        m.assemble(m.parts([load_rgb(p) for p in sup], cat, SEED))
        row = {"category": cat, "group": group, "threshold": thr, "reference_scores": u["ref"], "n_false_alarms": int((sc[0] > thr).sum()), "n_normal": len(sc[0]),
               "n_detected": int((sc[1] > thr).sum()), "n_anomalous": len(sc[1]), "supports": [_jpg(load_rgb(p), f"{cat}_support{i}.jpg") for i, p in enumerate(sup)],
               "images": []}
        for name, c, j in pick:
            i = int(idx[c][j])
            out = m.score(m.prepare_test([test["images"][i]], cat))
            s = float(out.image_scores[0])
            if abs(s - sc[c][j]) > 1e-6:
                raise RuntimeError(f"{cat} {name}: score {s} differs from the stored score {sc[c][j]}")
            np.save(OUT / f"{cat}_{name}_map.npy", np.asarray(out.patch_maps[0], np.float32))
            mask = cv2.resize((test["masks"][i] > 0).astype(np.uint8), _small(test["images"][i]).shape[1::-1], interpolation=cv2.INTER_NEAREST)
            np.save(OUT / f"{cat}_{name}_mask.npy", np.packbits(mask))
            row["images"].append({"case": name, "path": test["paths"][i], "score": s, "alarm": bool(s > thr), "jpg": _jpg(test["images"][i], f"{cat}_{name}.jpg"),
                                  "map": rel(OUT / f"{cat}_{name}_map.npy"), "mask": rel(OUT / f"{cat}_{name}_mask.npy"), "mask_shape": list(mask.shape),
                                  "defect_type": test["defect_types"][i]})
        cases.append(row)
        log.info(f"{cat}: threshold {thr:.3f}, false alarms {row['n_false_alarms']}/{row['n_normal']}, detected {row['n_detected']}/{row['n_anomalous']}")
    atomic_write_json(OUT / "cases.json", {"rule": __doc__, "detector": DET, "dataset": DS, "k": K, "seed": SEED, "alpha": ALPHA, "rule_name": "support_t",
                                           "cases": cases, "environment": environment_fingerprint()})
