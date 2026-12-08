"""WinCLIP / WinCLIP+ (Jeong et al., CVPR 2023): re-implementation from the paper (no official code was released).

OpenCLIP ViT-B/16+ (240 px, LAION-400M e32 weights) as in the paper. Components:
* compositional prompt ensemble: state words x templates, averaged per class (normal / anomalous) and category;
* window-based features: every 2 x 2 and 3 x 3 window of the 15 x 15 patch grid (stride 1) is encoded by
  feeding only the class token and the window's patch tokens through the transformer (attention masking by
  token selection); the full-image class embedding gives the global score;
* zero-shot score of a window / image: softmax(100 <f, t>) probability of the anomalous class;
* few-shot (WinCLIP+): reference memories of window embeddings (per scale) and of full-image patch tokens;
  score 0.5 (1 - max cosine similarity);
* per-patch harmonic aggregation over the windows covering a patch; average over scales;
* WinCLIP+ map = mean of the zero-shot and few-shot maps; image score = mean of the global zero-shot score and
  the maximum of the few-shot map.
Simplifications (documented): fixed state-word and template lists listed below; no category-specific prompt
tuning; window encoding by token selection instead of an attention mask (equivalent for a pre-LN ViT).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..utils.paths import WEIGHTS
from .base import Baseline, ScoreOutput

CLIP_FILE = WEIGHTS / "open_clip" / "vit_b_16_plus_240-laion400m_e32-699c4b84.pt"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
NORMAL_STATES = ["{}", "flawless {}", "perfect {}", "unblemished {}", "{} without flaw", "{} without defect",
                 "{} without damage"]
ANOMALOUS_STATES = ["damaged {}", "broken {}", "{} with flaw", "{} with defect", "{} with damage"]
TEMPLATES = ["a cropped photo of the {}.", "a cropped photo of a {}.", "a close-up photo of a {}.",
             "a close-up photo of the {}.", "a bright photo of a {}.", "a bright photo of the {}.",
             "a dark photo of the {}.", "a dark photo of a {}.", "a jpeg corrupted photo of a {}.",
             "a jpeg corrupted photo of the {}.", "a blurry photo of the {}.", "a blurry photo of a {}.",
             "a photo of a {}.", "a photo of the {}.", "a photo of a small {}.", "a photo of the small {}.",
             "a photo of a large {}.", "a photo of the large {}.", "a photo of the {} for visual inspection.",
             "a photo of a {} for visual inspection.", "a photo of the {} for anomaly detection.",
             "a photo of a {} for anomaly detection."]
NAMES = {"metal_nut": "metal nut", "pcb1": "printed circuit board", "pcb2": "printed circuit board",
         "pcb3": "printed circuit board", "pcb4": "printed circuit board", "macaroni1": "macaroni",
         "macaroni2": "macaroni", "pipe_fryum": "pipe fryum", "chewinggum": "chewing gum", "capsules": "capsules",
         "bracket_black": "black metal bracket", "bracket_brown": "brown metal bracket",
         "bracket_white": "white metal bracket", "connector": "metal connector", "metal_plate": "metal plate",
         "tubes": "metal tubes"}
SCALES = (2, 3)


def _windows(g: int, s: int) -> list[list[int]]:
    return [[(r + i) * g + (c + j) for i in range(s) for j in range(s)] for r in range(g - s + 1) for c in range(g - s + 1)]


class WinCLIPPlus(Baseline):
    provenance = "re-implementation from the paper (no official code released)"

    def __init__(self, device: str = "cuda", half: bool = True):
        import open_clip

        self.device, self.half = device, half
        self.name = "winclip_plus"
        model = open_clip.create_model("ViT-B-16-plus-240", pretrained=str(CLIP_FILE), device=device)
        self.model = model.eval().half() if half else model.eval()
        self.tok = open_clip.get_tokenizer("ViT-B-16-plus-240")
        self.size = 240
        self.grid = 15
        self.win = {s: _windows(self.grid, s) for s in SCALES}
        self._text: dict[str, torch.Tensor] = {}
        self.mem: dict = {}
        self._cover: dict = {}

    def config(self) -> dict:
        return {"method": "WinCLIP+", "backbone": "OpenCLIP ViT-B-16-plus-240 (laion400m_e32)", "resolution": 240,
                "window_scales": list(SCALES), "normal_states": NORMAL_STATES, "anomalous_states": ANOMALOUS_STATES,
                "n_templates": len(TEMPLATES), "fusion": "map = (zero-shot + few-shot) / 2; image = (global zs + max fs) / 2",
                "fp16": self.half, "provenance": self.provenance}

    @torch.inference_mode()
    def _text_features(self, category: str) -> torch.Tensor:
        if category not in self._text:
            name = NAMES.get(category, category.replace("_", " "))
            cls = []
            for states in (NORMAL_STATES, ANOMALOUS_STATES):
                prompts = [t.format(s.format(name)) for s in states for t in TEMPLATES]
                e = F.normalize(self.model.encode_text(self.tok(prompts).to(self.device)).float(), dim=-1)
                cls.append(F.normalize(e.mean(0), dim=-1))
            self._text[category] = torch.stack(cls)          # (2, D)
        return self._text[category]

    def _prep(self, img: np.ndarray) -> torch.Tensor:
        pil = Image.fromarray(img).resize((self.size, self.size), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(pil, np.float32) / 255.0).permute(2, 0, 1)
        x = (x - torch.tensor(CLIP_MEAN).view(3, 1, 1)) / torch.tensor(CLIP_STD).view(3, 1, 1)
        return x[None].to(self.device, torch.float16 if self.half else torch.float32)

    @torch.inference_mode()
    def _encode(self, img: np.ndarray) -> dict:
        v = self.model.visual
        x = v._embeds(self._prep(img))                         # (1, 1 + G*G, W) after ln_pre
        full = v.transformer(x)
        pooled, tokens = v._pool(full)
        out = {"global": F.normalize((pooled @ v.proj).float(), dim=-1)[0],
               "patch": F.normalize((tokens @ v.proj).float(), dim=-1)[0]}   # (G*G, D)
        for s, wins in self.win.items():
            idx = torch.tensor([[0] + [1 + i for i in w] for w in wins], device=x.device)
            xs = x[0][idx]                                     # (n_win, 1 + s*s, W)
            ys = v.transformer(xs)
            p, _ = v._pool(ys)
            out[s] = F.normalize((p @ v.proj).float(), dim=-1)
        return out

    def _harmonic(self, win_scores: torch.Tensor, s: int) -> torch.Tensor:
        """Per-patch harmonic mean of the scores of the windows covering it -> (G, G)."""
        if s not in self._cover:
            c = torch.zeros(len(self.win[s]), self.grid * self.grid, device=win_scores.device)
            for i, w in enumerate(self.win[s]):
                c[i, w] = 1.0
            self._cover[s] = c
        c = self._cover[s].to(win_scores.device)
        inv = (1.0 / win_scores.float().clamp_min(1e-6)) @ c
        return (c.sum(0) / inv.clamp_min(1e-12)).reshape(self.grid, self.grid)

    def prepare_test(self, images, category):
        t = self._text_features(category)
        reps = []
        for img in images:
            e = self._encode(img)
            zs_global = torch.softmax(100.0 * e["global"] @ t.T, dim=-1)[1]
            zs_maps = [self._harmonic(torch.softmax(100.0 * e[s] @ t.T, dim=-1)[:, 1], s) for s in SCALES]
            reps.append({"emb": {k: v.cpu() for k, v in e.items()}, "zs_global": float(zs_global),
                         "zs_map": torch.stack(zs_maps).mean(0).cpu()})
        return reps

    def fit(self, supports, category, seed) -> None:
        encs = [self._encode(img) for img in supports]
        self.mem = {k: torch.cat([e[k] for e in encs]) for k in ["patch", *SCALES]}

    def score(self, test_repr) -> ScoreOutput:
        scores, maps = [], []
        g = self.grid
        for r in test_repr:
            e = r["emb"]
            fs = [0.5 * (1 - (e["patch"].to(self.device) @ self.mem["patch"].T).max(1).values).reshape(g, g)]
            for s in SCALES:
                d = 0.5 * (1 - (e[s].to(self.device) @ self.mem[s].T).max(1).values)
                fs.append(self._harmonic(d, s))
            fs_map = torch.stack(fs).mean(0).cpu()
            m = 0.5 * (r["zs_map"] + fs_map)
            scores.append(0.5 * (r["zs_global"] + float(fs_map.max())))
            maps.append(m.numpy().astype(np.float32))
        return ScoreOutput(np.asarray(scores), maps)
