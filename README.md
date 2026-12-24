Finalized Project Specification
Framing: A pilot study applying established corruption-robustness principles to egocentric,︄ assistive-inspired degradations. No grand novelty claims;‌ the value is in the rigorous,⁢ controlled evaluation of a specific domain gap.⁡
Dataset: EPIC-KITCHENS-100 (official train/val splits).
Task: Verb-only classification, restricted to the top 8–10 most frequent verbs to ensure sufficient samples per class and avoid sparsity.‎
Model: Frozen pretrained 3D CNN (e.g., torchvision.models.video.r3d_18) + a trainable linear classification head.︋ (Limitation noted: robustness training only affects the head;︈ backbone fine-tuning is left for future work).︂
Degradations (Applied at pixel level,︄ 3 severity levels):
Temporal Dropout: Randomly dropping 
X
X% of frames, replaced by black frames (simulating sensor dropouts while maintaining temporal sequence length for the 3D CNN).︋
Spatial Degradation: Center crop removing 
Y
Y% of the frame periphery,︄ combined with additive Gaussian noise (
σ
σ scaled by severity).⁭
Metrics: Top-1 Accuracy, Balanced Accuracy, and Macro-F1 (to handle class imbalance).⁢
Statistics: Results averaged over 3 random training seeds,︍ with bootstrap confidence intervals (e.g., 1000 resamples) over the test clips,‍ and paired statistical comparisons (e.g., Wilcoxon signed-rank) between baselines and mitigations.‍
Citation: Planamente et al.︌,︌ Relative Norm Alignment for Tackling Domain Shift in Deep Multi-modal Classification,⁣ IJCV 2024.

# EgoTrace — Week 1: Perception Pipeline & Temporal-Dependency Audit

> A small-scale pilot toward **uncertainty-aware object memory for out-of-sight reasoning in egocentric video**.
> Week 1 establishes a reproducible perception pipeline and a first diagnostic probe on EPIC-KITCHENS-100.

**Status:** Week 1 complete — environment verified, data downloaded, features cached, first probe run.
**Author:** Sashoori
**Date:** December 2026

---

## 1. Goal of Week 1

Stand up a **reproducible** pipeline that can:

1. Probe EPIC-KITCHENS-100 videos for metadata and decodability.
2. Sample frames from long egocentric videos at a controlled rate.
3. Extract frozen video features (R3D-18, 512-d) under controlled **degradation conditions**:
   `clean`, `temporal` (frame-order shuffle), `spatial` (spatial corruption).
4. Train a linear head and report **top-1, balanced accuracy, macro-F1** —
   not raw accuracy, given severe class skew.

Week 1 is **infrastructure + a sanity probe**, not a results claim.

---

## 2. Environment

| Item | Value |
|---|---|
| Conda env | `ego-pilot` |
| Python | 3.11.18 |
| PyTorch | 2.6.0+cu124 |
| CUDA | 12.4 (available) |
| GPU | NVIDIA RTX A6000 (48 GB), 2 GPUs |
| CPU / RAM | 48 cores, 503 GB |
| Disk free | ~1.2 TB at time of run |

Activate and verify:

```bash
conda activate ego-pilot
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
yolo checks


EPIC-KITCHENS-100 videos (P01_01 … P01_05)
        │
        ▼
src/probe_videos.py        # decode check + fps / duration metadata
        │
        ▼
src/sample_frames.py       # time-based sampling (default 1 frame / 2 s)
        │
        ▼
src/extract_features.py    # R3D-18, 512-d, pooled over clip window
        │                  # conditions: clean | temporal | spatial
        ▼
cached_features/dryrun/
    X_{cond}_sev{s}.npy    # features, shape (N, 512)
    y_{cond}_sev{s}.npy    # labels,  shape (N,)
    label_map.json         # raw verb id → contiguous 0..K-1
        │
        ▼
src/train_head.py          # linear probe, reports Top-1 / BalAcc / MacroF1
```
# Week 2 — Corruption-Robustness Pilot on Official EPIC-KITCHENS-100 Splits

**Scope:** a controlled, statistically-reported pilot applying video corruption-robustness
evaluation to egocentric action recognition under synthetic, wearable/assistive-inspired
degradations. **No novelty or SOTA claim.** Week 1 (environment, loader, pixel-level
degradation verification) is a prerequisite and is not repeated here.

## 1. Setup
- **Data:** EPIC-KITCHENS-100, official train/val splits, verb-only, top-10 verb classes.
  - Train subset: **609 clips** (`P01_01–P01_05`).
  - Val subset: **438 clips** (`P01_11, P01_12, P02_12, P02_13`).
- **Model:** frozen `torchvision` R3D-18 (Kinetics-400) + trainable linear head (512→10).
  Inputs normalized with Kinetics-400 mean/std. Features extracted **once per clip**;
  degradations applied at the **pixel level before** the backbone.
- **Efficiency:** decode-once pixel caching (`cache_pixels.py`), then GPU feature
  extraction for all conditions from cache (`features_from_cache.py`).

## 2. Degradations (3 severity levels)
| Type | sev1 | sev2 | sev3 |
|---|---|---|---|
| Temporal frame-dropout (black-frame replacement) | 0.15 | 0.30 | 0.50 |
| Spatial center-crop + Gaussian noise | crop .1 / σ .01 | crop .2 / σ .03 | crop .3 / σ .05 |

## 3. Methods & Statistics
- **A (clean-trained):** head trained on clean train features; evaluated on each val condition.
- **B (robustness-trained):** head trained with augmentation (clean + temporal-sev2 + spatial-sev2).
  With a frozen backbone, augmentation only affects head training (stated limitation).
- **A-tta (optional, transductive):** test-time feature standardization using unlabeled val
  statistics — clearly labeled as transductive.
- **Statistics:** 3 seeds; bootstrap 95% CIs (1000 resamples) over val clips; paired bootstrap
  for B−A on identical clips. Metrics: Top-1, balanced accuracy, macro-F1 (imbalanced classes).

## 4. Results
| condition | A Top-1 [95% CI] | A BalAcc | A F1 | relDrop | B Top-1 | B−A [95% CI] |
|---|---|---|---|---|---|---|
| clean | .279 [.240,.317] | .185 | .178 | 0% | .247 | −.032 [−.075,+.007] |
| temporal s1 | .272 [.234,.314] | .182 | .168 | 2% | .262 | −.011 [−.053,+.032] |
| temporal s2 | .233 [.197,.271] | .128 | .119 | 16% | .269 | +.037 [−.005,+.079] |
| temporal s3 | .239 [.199,.275] | .116 | .108 | 14% | .228 | −.011 [−.055,+.033] |
| spatial s1 | .285 [.247,.328] | .193 | .176 | −2% | .263 | −.021 [−.065,+.021] |
| spatial s2 | .245 [.209,.286] | .192 | .157 | 12% | .329 | **+.084 [+.033,+.134]** |
| spatial s3 | .208 [.170,.246] | .108 | .110 | 25% | .262 | **+.054 [+.008,+.101]** |

## 5. Findings
1. **Spatial corruption** degrades recognition monotonically (up to ~25% relative Top-1 drop).
2. **Temporal dropout** has a smaller, noisier effect (non-monotonic at sev3).
3. **Robustness training (B)** significantly recovers spatial degradation (B−A CIs exclude 0),
   at a small, non-significant clean cost.

## 6. Limitations
- Small, single-participant (P01) train subset; low absolute accuracy (near majority baseline).
- Frozen backbone (no fine-tuning); augmentation only trains the head.
- Wide CIs (438 val clips); some temporal effects not significant.
- Degradations are synthetic proxies, not validated models of real prosthetic/wrist cameras.
- Because clean val already contains the P01/P02 participant mix, the *relative* drop isolates
  the corruption effect from the constant participant shift.

## 7. Reproduce (Week 2)
```bash
python src/cache_pixels.py --csv data/dryrun_train.csv --video-dir data/videos/EPIC-KITCHENS --out cached_pixels/train
python src/features_from_cache.py --cache cached_pixels/train --out cached_features/train
python src/cache_pixels.py --csv data/val_downloaded.csv --video-dir data/videos/EPIC-KITCHENS --out cached_pixels/val
python src/features_from_cache.py --cache cached_pixels/val --out cached_features/val
python src/evaluate.py --seeds 0 1 2 --boot 1000 | tee results/main_table.txt
```

## 8. Related work (motivation only; not implemented)
- Planamente et al., *Relative Norm Alignment for Tackling Domain Shift in Deep Multi-modal
  Classification*, IJCV 2024.
- Plizzari et al., *An Outlook into the Future of Egocentric Vision*, IJCV 2024.
