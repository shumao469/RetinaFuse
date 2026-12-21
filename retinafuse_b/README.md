# RetinaFuse-B: matched fusion experiments

This additive release documents RetinaFuse-B and the paired Frame-only, Equal-fusion and Global-weight-fusion controls. It leaves the Science Advances series in the repository root unchanged. B uses the same two-branch softmax architecture as the original RetinaFuse; its training durations are selected from recorded inner-selector validation Brier traces and the models are refitted from initialization. It is not the residual-gating experiment.

## Protocol

Five source-disjoint outer folds and seeds 42, 1042 and 2042 are matched across models. Five inner cross-fits select the classification threshold from balanced accuracy. The recorded selector durations in the protocol are fixed for replay; they were chosen from the earliest minimum Brier on the previously recorded selector trajectories. The outer refit uses their median duration. Average the last up to three checkpoint logits within a seed, apply softmax, then average probabilities across seeds. Confidence intervals use paired, class-stratified source bootstrap resampling conditional on the fitted models.

## Setup

Clone with submodules and install the root project's compute dependencies, including a compatible PyTorch/CUDA build, NumPy, pandas, scikit-learn, tqdm and einops. Run `python retinafuse_b/fetch_vendor.py` from the repository root. This verifies and copies the pinned upstream encoder into the B workspace. See `RIGHTS.md` for upstream terms.

Place the processed, matching `derived_input/<animal_id>.npz` files in `retinafuse_b/`. Each must contain `event_volume` (60×2×64×64) and `v2_stats` (12 values). The included manifests and fixed selector epochs are under `data/` and each arm's `protocol.json`. Original videos, cached tensors and checkpoint binaries are distributed separately. Check their hashes against the study's release manifests before reuse.

## Training and interventions

Run one task from the repository root, using CUDA. The task ID determines the output under `retinafuse_b/runs/`.

```bash
python retinafuse_b/primary/code/train.py --task '{"id":"fold1_Matched-RetinaFuse_v2_seed42","model":"Matched-RetinaFuse","stats":"v2","design":"fivefold","held_out":1,"partition_index":1,"seed":42}'
```

Use `Matched-frame` with `primary/code/train.py` for the frame control. Use `Equal-softmax` or `Global-softmax` with `fixed_controls/code/train.py` for independently trained fusion controls. Repeat for all five folds and three seeds. On PowerShell, pass the JSON task using quoting compatible with the installed shell or invoke the script from Python `subprocess` with a JSON argument.

After all B tasks are complete, run the matched held-out interventions:

```bash
python retinafuse_b/analysis/run_gate_interventions.py --output /path/to/new_output --device cuda:0
```

This reproduces the fixed-network perturbation protocol for descriptor neutralization and reassignment, temporal homogenization, shuffling, event thinning, and learned/frozen-clean/equal gate comparisons. Each held-out prediction uses the matching fold's scaler and checkpoint bundle. The runner checks baseline replay against saved predictions and exports per-seed, per-source and paired-effect tables. These tests characterize the fitted network's computations.

To check one trusted checkpoint and to summarize the completed matched runs:

```bash
python retinafuse_b/replay.py --model RetinaFuse-B --fold 1 --seed 42 --device cuda:0
python retinafuse_b/analysis/summarize.py --output /path/to/paired_estimates.csv
```

The code expects trusted local PyTorch checkpoint bundles. Training and full replay require the matching inputs and sufficient memory. The source-disjoint analysis is internal to the study cohort. The released fixed durations reproduce the recorded selector choices and do not constitute a fresh selector search.

The descriptor SHAP results in the root Science Advances benchmark retain their own checkpoint lineage. They should not be interpreted as RetinaFuse-B attributions. The B-specific fixed-network interventions are in `analysis/run_gate_interventions.py`.
