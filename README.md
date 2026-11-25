# fintrack

Desktop app for larval zebrafish pose estimation (12 keypoints: eyes, swim bladder, 9 tail points) on top of a
DeepLabCut model (zf_foundation shuffle 4):

- **Annotate**: load videos, adjust brightness/contrast for visibility, demo the model on single frames, run it on
  many videos and save the results.
- **Fine-tune**: add unseen videos, choose and label frames, review the labels, fine-tune the model.

Status: in development.

## Install

fintrack runs in its own conda environment `fintrack`, separate from other DeepLabCut environments:

```
conda env create -f environment.yml
conda activate fintrack
```

Install the package into that environment once (`pip install -e .`), then start the app with `fintrack` or
`python -m fintrack`.

## Tests

From the repo root, inside the `fintrack` environment (pytest imports the package from `src/`, no install needed):

```
python -m pytest
```

Qt tests run headless (`QT_QPA_PLATFORM=offscreen` is set by `tests/conftest.py`). Tests that need the base model
package, a GPU, or a long run are marked `model`, `gpu` and `slow`; skip them with e.g. `-m "not slow"`.
