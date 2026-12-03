# PointRend and CascadePSP: notes for our refiner

PDFs are in this folder. Read 2026-11-29 for "priority 2: make each step improve" (later steps currently add
almost nothing: K1 -> K4 is +0.0 to +0.3 quality on fold 0).

## PointRend (Kirillov, Wu, He, Girshick; FAIR, CVPR 2020)

**Idea.** Treat segmentation as rendering. Graphics renderers spend compute where values change fast (edges)
and interpolate flat regions (adaptive subdivision). CNNs predict on a coarse regular grid (1/8 for semantic
segmentation, 28x28 per object in Mask R-CNN), so interiors are oversampled, edges undersampled, and boundaries come out blobby.

**Architecture** (a module added on top of an existing segmenter):
- **Point selection.**
  - *Inference:* start from a coarse mask (e.g. 7x7). Each step: upsample 2x bilinearly, then re-predict only the
    N most uncertain points (probability closest to 0.5). Repeat to the target size (5 steps, 7x7 -> 224x224,
    N = 28^2 per step).
  - *Training:* not iterative. Draw kN random candidates, keep the beta*N most uncertain under the coarse
    prediction, fill the remaining (1-beta)N uniformly. Best: k = 3, beta = 0.75.
- **Features at each point:** fine features bilinearly interpolated from a stride-4 CNN map (FPN P2, 256-d),
  concatenated with the coarse prediction's logits there (global and semantic context).
- **Point head:** small MLP (3 x 256), shared across all points and all subdivision steps; coarse logits
  re-appended at every layer. Trained with BCE/CE on the sampled points only.

**What's new:** computation and loss only at adaptively chosen points; output resolution decoupled from compute
(224x224 masks for 0.9 GFLOPs vs 34 GFLOPs for a dense head, Table 2).

**What works:**
- Instance (Mask R-CNN R50-FPN): COCO AP +1.1, AP on LVIS labels +2.1, Cityscapes +2.8. Holds for larger backbones.
- Semantic (Cityscapes): DeepLabV3 +1.2 mIoU, SemanticFPN +0.9 / +1.1.
- Most of the gain comes from resolution (28x28 -> 224x224). At the same 28x28 it is still +0.9 AP.
- Saturates fast: more points per step and a deeper or wider point head barely matter.
- Training sampling: mild bias toward uncertain points is best. Fully biased (beta = 1) is worse than uniform:
  training needs coverage (Table 4).
- IoU-style metrics barely reward boundary gains; the visual improvement is larger than the metric gain.

**Infrastructure:** Detectron2, ResNet-50/101 + FPN, 1x schedule, COCO and Cityscapes. 14^2 training points per
box, 28^2 per inference step. Semantic: about 2k training points, 8,096 per inference step. Code public.

## CascadePSP (Cheng, Chung, Tai, Tang; HKUST/Tencent, CVPR 2020)

**Idea.** A class-agnostic, model-agnostic refiner: image + rough mask -> better mask, for any segmenter, at any
resolution (up to 4K). Trained only on low-resolution data, never fine-tuned on the target model.
Structurally close to us: a frozen segmenter's output, refined by a separate network.

**Architecture:**
- **Refinement module (RM):**
  - Input: RGB concatenated with three masks (the initial one plus coarser outputs, upsampled).
  - Backbone: PSPNet-ResNet-50 (stride-8 features, pyramid pooling at 1, 2, 3, 6); skip connections at strides 4 and 2.
  - Outputs at strides 8, 4 and 1.
- **Losses per scale:**
  - stride 8: cross-entropy (structure);
  - stride 4: mean of CE and L1+L2;
  - stride 1: L1+L2 plus a **gradient loss**, the L1 difference between Sobel gradients of the 3x3-mean-filtered
    prediction and label (alpha = 5).
- **Cascade = the same RM applied repeatedly:**
  - *Global step:* 3 passes on the downsampled image (long side 900). Pass 1 has the input mask in all three mask
    channels; each later pass swaps one channel for the previous output, so the initial mask stays visible.
  - *Local step:* full-resolution L x L crops (stride L/2 - 32), a 2-pass cascade (strides 4, 1), overlaps
    averaged. Only needed above about 900 px.
- **Training data:** about 36k images from 4 saliency/few-shot datasets (>1,000 classes), 224x224 crops. The input
  masks are labels with the contour subsampled, then randomly **dilated and eroded**. Real model outputs are
  avoided on purpose, to prevent overfitting to one segmenter.

**What's new:** a generic refiner trained on label perturbations; a cascade that reuses one module and feeds
coarse outputs back; global + local for high resolution; per-scale losses with the gradient loss. Also the BIG
high-resolution dataset and the mBA boundary-accuracy metric.

**What works:**
- Mostly boundaries:
  - PASCAL VOC: IoU +1.3 to +3.9, mBA +8.7 to +11.7.
  - BIG: IoU +2.6 to +5.5, mBA +12.1 to +15.7.
  - ADE20K, where "stuff" classes are less object-like: +0.7 to +1.0 mIoU.
- **The first refinement does most of the work:** a plain FCN refiner gives +1.33 IoU / +8.7 mBA, the full
  3-level cascade +1.88 / +10.4, so the extra passes add about +0.5 IoU / +1.7 mBA (Table 1).
- Losses: CE only +1.60 / +9.39; the full combination with the gradient loss +1.88 / +10.4.
- Global step drives IoU (structure), local step drives mBA (detail).
- Failure mode: can't fix large semantic errors; with no class semantics it snaps to colour edges.

**Infrastructure:** PyTorch, PSPNet-R50, Adam (lr 3e-4 for 30k iterations, then 3e-5 for 30k), batch 9, about
16 h on two 1080 Ti; 3.16 GB at L = 900. Code and data public.

## What this means for us

Our step: 64x64 tokens (stride 16) -> 4-layer global-attention core -> head with a bilinear coarse map and a
full-resolution CNN that sees image edges. So we are already dense and full-resolution. PointRend's
resolution-for-compute trick and CascadePSP's global/local machinery for 4K don't apply.

**Neither paper fixes idle steps.** In both, later iterations help only because they get something new by
design: finer resolution (PointRend subdivision) or higher-resolution crops and a different output scale per pass
(CascadePSP). Neither shows a shared step improving its own answer at fixed resolution, which is our situation:
every step sees the same image, features and resolution, and step 1 uses them up. CascadePSP's own ablation
shows our pattern (first pass does most of the work). To make later steps matter, they need new information
per step, and a single step must not be able to use all of it.

### Changes inspired by the two papers

1. **Inference: what each step reads (PointRend).**
   - Each step attends to a limited budget of uncertain pixels and **predicted** edges of y_t, with finer
     features there (stride-4 z or a stride-4 image map, allowed inside the loop).
   - The set comes from y_t, so it changes every step. True boundaries come from labels and can't be used at inference.
   - **The budget is essential.** Without a cap on pixels per step (or on |dy| per step), step 1 absorbs the new
     ability and steps 2-4 stay idle.
   - Biggest change on this list, and untested in a fixed-resolution loop: a hypothesis, not a published result.
2. **Training: what each step is trained on.**
   - **Edge-shifting damage (CascadePSP):** randomly dilate or erode roads by r px, at several strengths, as a new
     off-grid damage kind. Targets what calibration measured (about half of near-edge road pixels missed, about
     2 px too narrow per side on roads around 40 px wide; `calib.py`).
   - **Loss weighted by uncertainty in each step's input y_{t-1} (PointRend sampling):** train each step hardest
     on what is still unresolved. Keep coverage: mostly uncertain pixels plus some uniform ones (fully biased did
     worse than uniform in PointRend).
   - Note: damage exists only in training. It makes later steps *able* to repair varied states; it doesn't give
     them new information at inference.
3. **Loss: what "better" means (CascadePSP).**
   - Gradient (Sobel) loss at full resolution: a cheap boundary-alignment term, tamer than soft BIoU.
   - Per-scale supervision inside the step: coarse map vs downsampled label (structure, CE), full output with
     boundary terms.
   - These target boundaries and the score (priority 1), not iteration itself.

Suggested order: edge-shifting damage and uncertainty-weighted loss first (cheap, one flag each), then the
gradient loss, then the uncertain-pixel reader (architecture change).
