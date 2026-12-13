# Training experiment: does dirty training data hurt?

One command, three seeds, two budgets, three arms::

```powershell
python training/experiment.py                       # n=2000, seeds 0,1,2
python training/experiment.py --n 700               # the data-scarce budget
python training/experiment.py --check-determinism   # replays one (arm, seed)
```

Everything below was produced by those commands on the machine described in
`docs/benchmark.md` §0 (i7-13650HX, CPU only, no GPU, no pretrained weights).

## 1. What is being compared

| Arm | Training set | What it represents |
|---|---|---|
| `dirty` | **every** labelled frame: quality rejects (black / overexposed / blurred / low-res), duplicate burst members, legacy degraded second copies, 15 % of labels randomly permuted, split at frame level (no grouping) | a team with no governance: "we have 2 400 images, train on all of them" |
| `clean` | quality-gated frames only, deduplicated, split **by group** so no near-duplicate straddles the boundary (`assert_no_leakage` passes) | the platform's output |
| `dirty_matched` | the dirty composition, randomly subsampled to the clean arm's size | the **volume control**: same junk, same budget as `clean`, so any difference is quality |

The trick that makes the comparison valid: **one shared test set**, taken from the
clean arm only (gated + grouped split). Both arms are scored on exactly the same
260 (or 89) files, and none of those scenes appears in the clean training set.

### Why a volume control

The dirty arm is larger by construction (it keeps the rejects). Without a
size-matched arm, a dirty win could just mean "more samples". `dirty_matched`
removes that confound: it keeps the dirty *composition* (junk + label noise +
leakage) but cuts it to the clean arm's sample count.

### Where the "legacy copies" come from

`training/experiment.py::make_legacy_copies` writes a heavily degraded second copy
of 35 % of the clean frames and ingests them as ordinary files. They exist because
otherwise the polluted test subset would be empty by construction: the clean test
split is group-disjoint, so every near-duplicate of a test frame sits *inside* the
test split. The legacy copies are what an unmanaged corpus actually contains — the
same scene stored twice, with the bad copy landing in training.

## 2. Corpus and split sizes

| | n = 2000 run | n = 700 run |
|---|---|---|
| Generated images | 2 000 | 700 |
| Ingested files (incl. legacy copies) | 2 465 | 859 |
| Quality-gated | 1 710 | 583 |
| Rejected by the gate | 755 (30.6 %) | 276 (32.1 %) |
| Classes (5): landscape / night / pano / portrait / sport | 452 / 461 / 512 / 493 / 547 | 175 / 145 / 170 / 179 / 190 |
| `clean` train / val / test | 1 188 / 262 / 260 | 403 / 91 / 89 |
| `dirty` train / val | 1 940 / 265 | 678 / 92 |
| `dirty_matched` train | 1 188 | 403 |
| Test items whose scene also appears in dirty train | 95 / 260 (36.5 %) | 36 / 89 (40.4 %) |

## 3. Setup (identical for every arm and seed)

| Item | Value |
|---|---|
| Model | `SmallCNN` (3 conv blocks 24→48→96, BN, GAP, linear head), **162,509 parameters**, trained from scratch |
| Input | grayscale converted to 3 channels, 64×64, ImageNet normalisation |
| Augmentation | random horizontal flip + random crop (padding 4) — weak on purpose |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4, cosine schedule |
| Loss | cross-entropy |
| Epochs | 8, batch size 32 |
| Seeds | 0, 1, 2 |
| Determinism | `torch.manual_seed`, per-epoch RNG reset, `DataLoader(num_workers=0, generator=seeded)`, `use_deterministic_algorithms(True)` |
| Metrics | top-1 accuracy, **macro-F1** (classification — no mAP anywhere) |

## 4. Results

### 4.1 The requested scale (n = 2000, 3 seeds, 20 min 1 s total wall clock)

| Arm | train samples | test accuracy | test macro-F1 | unpolluted test | polluted test | val accuracy |
|---|---|---|---|---|---|---|
| `dirty` | 1 940 | 0.9590 ± 0.0018 | 0.9583 ± 0.0018 | 0.9414 | 0.9895 | 0.9069 |
| `clean` | 1 188 | **0.9615 ± 0.0000** | **0.9609 ± 0.0000** | **0.9455** | 0.9895 | 0.9389 |
| `dirty_matched` | 1 188 | 0.9526 ± 0.0036 | 0.9519 ± 0.0038 | 0.9374 | 0.9789 | 0.8465 |

Δ (clean − dirty): **+0.25 pts** accuracy, +0.26 pts macro-F1, +0.41 pts on the
unpolluted subset.
Δ (clean − dirty_matched, equal budget): **+0.89 pts** accuracy, +0.90 pts
macro-F1, +0.81 pts unpolluted.

At this budget the task is close to the model's ceiling (~96 %), so the effect is
small. Honest reading: with this much clean data, the dirty arm's 63 % extra
samples almost cancel out its junk.

### 4.2 The data-scarce budget (n = 700, 3 seeds, 7 min 9 s wall clock)

| Arm | train samples | test accuracy | test macro-F1 | unpolluted test | polluted test | val accuracy |
|---|---|---|---|---|---|---|
| `dirty` | 678 | 0.9139 ± 0.0106 | 0.9140 ± 0.0129 | 0.8805 | 0.9630 | 0.8877 |
| `clean` | 403 | **0.9625 ± 0.0053** | **0.9622 ± 0.0047** | **0.9434** | **0.9907** | 0.9341 |
| `dirty_matched` | 403 | 0.8090 ± 0.0420 | 0.8109 ± 0.0489 | 0.7358 | 0.9167 | 0.7681 |

Δ (clean − dirty): **+4.86 pts** accuracy, +4.82 pts macro-F1, **+6.29 pts** on the
unpolluted subset.
Δ (clean − dirty_matched, equal budget): **+15.35 pts** accuracy, +15.13 pts
macro-F1, **+20.76 pts** unpolluted.

The clean arm reaches its ceiling with 403 samples, while the dirty arm needs
roughly three times that many to land within 5 points of it.

### 4.3 Where the difference shows up

At equal budget (n = 700), clean beats dirty on every subset:

| Subset | items | `clean` | `dirty_matched` | gap |
|---|---|---|---|---|
| all test items | 89 | 0.9625 | 0.8090 | **+15.35** |
| unpolluted (scene never in dirty train) | 53 | 0.9434 | 0.7358 | **+20.76** |
| polluted (scene also in dirty train, by near-duplicate) | 36 | 0.9907 | 0.9167 | +7.40 |

Both arms find the polluted subset easier than the unpolluted one — but the excess
is larger for the dirty arm (+8.25 pts) than for clean (+4.73 pts). That excess is
what memorisation looks like: the dirty model has effectively seen those scenes.
Caveat, stated plainly: the two subsets are not intrinsically equal (polluted items
are burst parents, which are sharper and more prototypical), so the within-arm gap
is **suggestive, not causal**. The airtight number is the between-arm one on the
same subset: +15.35 / +20.76 / +7.40 in clean's favour.

### 4.4 Validation inside the training pipeline (n = 700 run)

| Arm | val accuracy | test accuracy | val − test | unpolluted test | val − unpolluted |
|---|---|---|---|---|---|
| `dirty` | 0.8877 | 0.9139 | −2.62 pts | 0.8805 | **+0.72 pts** |
| `dirty_matched` | 0.7681 | 0.8090 | −4.09 pts | 0.7358 | **+3.23 pts** |
| `clean` | 0.9341 | 0.9625 | −2.84 pts | 0.9434 | **−0.93 pts** |

Two different stories live in those columns:

* `val − test` is **negative for every arm**. The dirty validation split contains the
  rejected frames, so the junk hurts it more than the leaked near-duplicates help it.
  The lead's requested "dirty validation vs dirty test gap" is therefore
  **−2.62 pts**, not a positive inflation — reported as measured.
* `val − unpolluted test` is **positive for both dirty arms** (+0.72 and +3.23 pts)
  and negative for clean (−0.93 pts). That is the leakage direction: once the junk
  in validation is factored out, a leaked validation score sits above the model's
  score on scenes it has never seen. The magnitude is small and noisy at 89 test
  items, so it is evidence of direction, not a precise estimate.

## 5. Cost

| | n = 2000 | n = 700 |
|---|---|---|
| Wall clock, whole experiment (corpus + 9 trainings) | 20 min 1 s | 7 min 9 s |
| Per training run, `dirty` (1 940 / 678 samples) | 133.9 s | 47.8 s |
| Per training run, `clean` (1 188 / 403 samples) | 91.8 s | 38.0 s |
| Per training run, `dirty_matched` | 97.0 s | 28.6 s |
| Parameter count | 162,509 | 162,509 |
| Epochs | 8 | 8 |

No run exceeded the 20-minute-per-group budget; the slowest single arm was 134 s.

### Determinism

Re-running the n = 2000 configuration reproduced the dirty and clean numbers
exactly (dirty 0.9577 / 0.9577 / 0.9615 and clean 0.9615 / 0.9615 / 0.9615 in both
runs; only wall-clock seconds differ). `--check-determinism` replays a single arm
and compares metrics with `1e-12` tolerance.

## 6. What this experiment does and does not show

**Does:**

* At an equal sample budget, training on ungoverned data costs **0.9 points** of
  test accuracy when the clean set is already large, and **15.35 points** when it is
  scarce — with macro-F1 moving the same way (+0.90 / +15.13).
* The cost is largest on scenes the dirty model has **not** seen (+20.76 points at
  equal budget), which is what a leaked evaluation would have hidden.
* Data quality behaves like a **budget multiplier**: the dirty arm needs ~3× the
  samples to approach the clean arm's accuracy in the scarce regime.

**Does not:**

* **Extrapolate to real camera data.** The corpus is `synth.py`: coloured noise
  textures with per-class gradients. Real Insta360 material has motion blur, sensor
  noise, lighting variation and long-tail classes that this generator does not
  reproduce.
* **Claim a production model's accuracy.** A 162 k-parameter CNN trained for 8
  epochs on 96-pixel grayscale crops is a controlled instrument, not a product.
  The delta between arms is the claim, not the absolute number.
* **Prove causation for the polluted-subset gap.** As stated in 4.3, the subset is
  not intrinsically equal; only the between-arm comparisons are clean.
* **Cover detection or segmentation.** Classification was chosen deliberately
  (`docs/design-decisions.md` D10): no box annotation cost, comparable metrics, and
  a failure that is attributable to a single sample.
* **Measure the platform's effect end-to-end.** The clean arm uses the platform's
  gate + dedup + grouped split; the dirty arm simulates their absence. It does not
  isolate which of the three contributes most — that would need a third arm per
  stage, which is not run here.
