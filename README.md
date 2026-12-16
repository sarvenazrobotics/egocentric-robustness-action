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
