# AUT-2802 Machine Vision — RegNet branch

My third of the group exam: **`regnet_x_1_6gf`** on Oxford-IIIT Pet (37 breeds).
Groupmates cover Inception v3 and EfficientNet.

Swap model with `--model` on every script. `--model swin_t` is a one-line
change to the attention-based alternative if we decide to go that way.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision          # add --index-url .../cu121 on a CUDA box
pip install -r requirements.txt
```

Dataset downloads automatically on first run into `../data/` (~800 MB).

## Run order

```bash
# (c)(III) augmentation figures — fast, do this first to sanity-check the pipeline
python visualize_aug.py

# (a) parameter/architecture table
python models.py

# (b) default vs random weights  [~2 runs]
python experiment_b.py --model regnet_x_1_6gf --epochs 30 --fair-random-lr

# (c) regularisation + augmentation ablation  [7 runs — the long one]
python experiment_c.py --model regnet_x_1_6gf --epochs 30

# (d) Ray Tune sweep, then retrain the winner and report TEST accuracy
python tune_d.py --model regnet_x_1_6gf --num-samples 20 --max-epochs 15
python retrain_best.py --model regnet_x_1_6gf --seeds 42 43 44

# optional extra: capacity scaling inside the RegNet family
python scaling_study.py
```

Outputs land in `../results/` (JSON + CSV) and `../results/figures/` (PNG).
Every script prints a preformatted summary table — paste those straight into
the report.

### If you are on this Mac (MPS)

Parts (b) and (c) are fine. Part (d) is not: a 20-trial sweep on MPS will take
many hours. Run `tune_d.py` on Colab or the uni cluster. Lower
`--num-samples 8 --max-epochs 8` if you must do it locally.

---

## Report notes — the reasoning behind the choices

### (a) Why RegNet_X and not RegNet_Y
RegNet comes from *Designing Network Design Spaces* (Radosavovic et al., 2020):
rather than searching for one architecture, the authors search for **rules**
that describe a good family, arriving at quantised linear width/depth
progressions. That is a third distinct design philosophy next to Inception's
hand-crafted multi-branch blocks and EfficientNet's NAS-found block plus
compound scaling.

RegNet_**Y** = RegNet_X + squeeze-and-excitation. EfficientNet's MBConv blocks
*also* use SE, so picking RegNet_Y would make two of our three models share a
mechanism and muddy the comparison. RegNet_X keeps them cleanly separable.

The `1_6gf` suffix is **compute, not parameters** — ~1.6 GFLOPs per forward
pass (~9M params). It sits between EfficientNet-B0 (~0.4 GFLOPs) and
Inception v3 (~5.7 GFLOPs), so the three-way comparison is roughly
compute-matched rather than confounded by capacity.

> Pull exact params/GFLOPs/top-1 from the torchvision model table and cite it;
> don't use the approximations above as report numbers.

### (b) Fairness of the comparison
`experiment_b.py` changes exactly one variable: the initial weights. But a
random-init network wants a larger LR and more epochs than a fine-tuned one,
so an identical budget understates it. `--fair-random-lr` adds a third arm
with its own LR. Report both and note that the conclusion doesn't depend on
which you use — that pre-empts the obvious objection.

Expect default weights to win by a wide margin. With ~2,944 training images
over 37 classes (~80 per class), there is nowhere near enough data to learn
general visual features from scratch.

### (c)(I) Why these augmentations for *this* task
- **RandomResizedCrop(scale 0.7–1.0)** — pets fill most of the frame; cropping
  harder than ~0.7 often removes the head, which carries most of the
  breed-discriminative detail.
- **RandomHorizontalFlip** — safe, animals are near bilaterally symmetric.
- **RandomRotation(±15°)** — handheld pet photos are mildly off-axis.
- **ColorJitter with hue ≈ 0.02** — deliberately near-zero. This is *breed*
  classification, and coat colour is label-relevant: aggressive hue jitter
  turns a ginger cat grey and destroys the signal. Brightness/contrast jitter
  models lighting variation and is safe. **Good discussion point.**
- **No vertical flip** — upside-down pets do not occur at test time.

### (c)(II) Cutout
Implemented in `data.py` per DeVries & Taylor (2017), applied **after**
Normalize so the hole equals the dataset mean colour. Hole centres are sampled
uniformly then clipped, so border holes are partially outside the frame — that
is the original behaviour and it makes the occluded area vary. It forces the
network to use distributed evidence (body, fur texture) rather than only the
face.

### Caveat to discuss: augmentation on the validation set
The exam asks for augmentation applied randomly to **training and validation**
data, so `augment_val=True` is the default. Consequence worth a sentence:
validation metrics become noisier and systematically lower than clean-image
accuracy, so early stopping and Ray Tune are selecting on a harder,
higher-variance signal. The held-out **test** set is always deterministic, so
final reported numbers stay comparable. `--no-augment-val` runs the
conventional setup if you want to show the difference.

### (d) Tuning method
- **Random search** over the space in `tune_d.py`. Bergstra & Bengio (2012):
  at equal budget random beats grid, because grid wastes trials on dimensions
  that don't matter. `--search optuna` switches to TPE (Bayesian) for a
  comparison.
- **ASHA** (Li et al., 2018) — trials report val accuracy every epoch and the
  scheduler kills the weakest at exponentially spaced rungs, concentrating
  compute on promising configs. This is what makes 20 trials affordable.
- Selection on best validation accuracy.

`retrain_best.py` then retrains the winner to convergence and evaluates once
on test. **Quote that number, not the sweep's best val accuracy** — the latter
is a max over many trials and therefore optimistically biased.

## Results (run 2026-12-09, torch 2.9.1, Apple MPS)

All numbers below are real output, not estimates. Regenerate every table with
`python analyse.py`; no retraining needed.

Splits: train 2,944 / val 736 / test 3,669, 37 classes. `regnet_x_1_6gf` has
8,310,917 parameters with the 37-class head.

### (b) Initialisation — the clearest result in the report

| initialisation          | best val | **test** | epochs      |
|-------------------------|---------:|---------:|-------------|
| ImageNet default        |  94.97%  | **92.01%** | 25 (early)  |
| Random, same LR (1e-3)  |  10.33%  | **10.33%** | 30 (capped) |
| Random, tuned LR (1e-2) |  33.70%  | **31.37%** | 30 (capped) |

Default weights win by ~61 points. The tuned-LR arm matters: raising the LR
triples random-init performance, so the gap is not an artefact of giving both
arms one recipe. Pretrained hits 72% val after a SINGLE epoch. Both random
arms were still improving at the 30-epoch cap — say so; they are undertrained,
and a longer budget would narrow but not close the gap at ~80 images/class.

### (c) Regularisation — the subtle result, handle carefully

Final test accuracy is **flat**: 91.47%-92.20%, a 0.74 pp spread against a
0.88 pp 95% CI half-width (n=3,669) and a 0.55 pp seed-to-seed sd measured in
part (d). The seven configurations are statistically indistinguishable on
final test accuracy. That is the honest headline.

The mechanism is still visible at **matched epochs** (mean over epochs 11-16):

| config      |  val   | gap  |
|-------------|-------:|-----:|
| baseline    | 92.82% | 4.50 |
| wd          | 92.98% | 4.33 |
| cutout_only | 93.12% | 4.04 |
| geo         | 94.29% | 3.40 |
| geo_color   | 93.98% | 3.43 |
| full_cutout | 93.98% | **3.22** |

Augmentation buys ~+1.5 pp val accuracy and ~-1.3 pp gap: faster, cleaner
convergence, not a higher ceiling. Cutout alone is weakest and noisiest.

**Do not use a single-epoch gap.** The per-epoch gap moves 0.4-1.1 pp between
adjacent epochs, enough to reverse the ranking, and early stopping ends each
run at a different epoch so final-epoch gaps are not comparable at all.
`analyse.py` averages over a window that every run reached.

### (d) Ray Tune — 20 trials, ASHA pruned 11, 0 errors

Best config: `lr 5.4e-3, SGD, batch 16, wd 2.5e-6, no cutout, no colour jitter`
(sweep best val 95.65%).

Retrained over seeds 42/43/44: **test 91.06% +- 0.55**.

Two findings worth the discussion marks:

1. **Optimiser dominates.** SGD worked across lr 1e-4..1e-1 (mean val 61.5%);
   AdamW collapsed to ~3% above lr ~1e-3 (mean val 32.9%). Adam's per-parameter
   adaptive steps are far too large for a pretrained backbone and destroy the
   ImageNet features within a few hundred updates.
2. **Tuning did not beat sensible defaults.** 91.06 +- 0.55% tuned vs 92.01%
   untuned in part (b) and 92.20% for the plain `wd` config in part (c). With
   a 736-image validation set, 15-epoch trials and the best-of-20 selection
   rule, the sweep partly fits validation noise. This is a real and reportable
   phenomenon - do not hide it, and note that the sweep's 95.65% val is a max
   over trials and therefore optimistically biased.

## Honest status

Everything above was executed on 2026-12-09 (torch 2.9.1, torchvision 0.24.1,
ray 2.61.0, Apple MPS, env1). Three real bugs were found and fixed during the
first runs - all three produced plausible-looking output rather than crashing:

1. **`non_blocking=True` corrupts results on MPS.** The async host->device copy
   is read before it lands, so images and labels decouple. Same weights, same
   data: 1.09% accuracy with the async transfer, 90.62% blocking. It is
   nondeterministic (1.09% one run, 10.87% the next) and the loss still looks
   plausible, so it never looks like a failure. Safe on CUDA (pinned memory +
   stream ordering), unsafe on MPS. Now gated on `torch.cuda.is_available()`.
   **The first part (b) run reported pretrained 26.19% vs random 26.36% and
   exited 0.** Tell your groupmates if they are on Apple Silicon.
2. **DataLoader deadlock on macOS.** `num_workers>0` uses `spawn`, which
   re-imports the main module in every child; it hung at 0% CPU. Now 0 off
   CUDA, which took an epoch from hung to 32s.
3. **Rotation left black corners.** Rotating the already-cropped 224px image
   produced triangular fill absent at test time. Rotation now runs before the
   crop.

Run order and scripts are unchanged; `analyse.py` is new.
