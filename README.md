# fintrack

Desktop app for larval zebrafish pose estimation (12 keypoints: eyes, swim bladder, 9 tail points) on top of a
DeepLabCut model (zf_foundation shuffle 4):

- **Annotate**: load videos, adjust brightness/contrast for visibility, demo the model on single frames, run it on
  many videos and save the results.
- **Fine-tune**: add unseen videos, choose and label frames, review the labels, fine-tune the model.

Status: in development.

## Install

fintrack runs in its own conda environment called `fintrack`, separate from your other DeepLabCut environments.
Open an Anaconda Prompt, go to the fintrack folder and run this once (Windows):

```
conda env create -f environment.yml
```

This one command creates the environment and installs fintrack into it. Start it as described under First start.

Notes:

- To update fintrack after getting a new version of this folder, run `pip install -e .` in the fintrack folder with
  the environment active (`conda activate fintrack`). This is needed only when the update changes fintrack's
  requirements or commands; code changes take effect without it.
- **Do not upgrade DeepLabCut.** The environment pins DeepLabCut `3.0.0rc3`; fine-tuning relies on that version's
  internals. With another version, fine-tuning stops with the message "Fine-tuning needs DeepLabCut 3.0.0rc3".
- For the GPU you need an up-to-date NVIDIA driver. Without a GPU, fintrack runs on the CPU (slower).

## First start

```
conda activate fintrack
fintrack
```

(`python -m fintrack` does the same.) A start dialog asks you to create a new project or open an existing one. The
status bar at the bottom shows which device (GPU or CPU) fintrack is using.

## Import the base model package

fintrack needs the base model (the `zf_foundation_s4` package) once:

1. Open the **Models** tab.
2. Click **Import** and choose the `zf_foundation_s4` folder (or its `.zip` file).
3. The imported model becomes the default model.

## Desktop shortcut

Inside the `fintrack` environment, from the fintrack folder:

```
python scripts/create_shortcut.py
```

This puts `fintrack.lnk` on your Desktop; double-click it to start fintrack without a console window. Use
`--dest <folder>` to put it somewhere else, and `--dry-run` to only print what would be done.

## Settings

The **Settings** tab is stored per user (`%LOCALAPPDATA%\fintrack\settings.json`). Press **Save** to keep changes;
**Restore defaults** resets the fields (press **Save** afterwards to keep that).

- **Device**: Automatic (GPU if available), GPU or CPU. Takes effect the next time fintrack starts. If the GPU is
  not available, fintrack uses the CPU and says so in the status bar.
- **Full base training set**: the folder of the DeepLabCut project that holds the full base training set, used by
  fine-tuning with "full" training data. Leave it empty to use the base model's own project.
- **Default filters**: tail-chain search, likelihood cut-off, speed limit and gap fill that new projects start
  with. A project that already has its own filter settings keeps them.

## Annotate outputs

An annotation run writes, per video, into the output folder you choose:

- `<video>_fintrack.h5` and `<video>_fintrack.csv`: the poses in the standard DeepLabCut single-animal format
  (x, y, likelihood per keypoint; one row per frame, frame numbers start at 0).
- `<video>_fintrack.json`: what produced them (model, adjustments, filter settings, date, fps, ...).
- `<video>_fintrack_flags.csv`, only when the likelihood cut-off is on with the action **Flag**: one row per frame
  (same frame numbers as the pose file) and one column per keypoint, `1` where that point is flagged (its likelihood
  is below the cut-off, or a filter rejected or gap-filled it) and `0` otherwise. Flagged points keep their
  positions in the pose file; the flags file tells you which ones to distrust. The `.json` records the cut-off and
  how many points and frames were flagged under `"flags"` (`null` when no flags file was written). With the action
  **Remove** the low points are blanked in the pose file instead and no flags file is written.
- Optional: `<video>_fintrack_labeled.mp4` (the video with the pose drawn) and `<video>_fintrack_quality.html`.

Old results of the same name are replaced only when the new run of that video succeeds; if an old file is open in
another program (e.g. Excel), that video fails at once and its old files stay untouched.

## Review labels

On the **Fine-tune** tab, **Review labels** shows every labeled frame as a tile with its points and quality-check
warnings (a red border marks a frame worth a second look). Select tiles, then decide:

- Click selects one tile (and makes it the current one); **Ctrl+click** adds or removes a tile; **Shift+click**
  selects the range from the current tile; **Select all** (Ctrl+A) and **Clear selection** do what they say.
  Selected tiles have a blue ring.
- **Approve** (A), **Reject** (R) and **Relabel** act on every selected tile. With one tile selected, Relabel opens it
  in the labeling window; **E** or **Enter** always opens just the current tile.
- Decisions are saved with **Save** (Ctrl+S) or when you close the window. Only approved frames are used for
  fine-tuning.

## Fine-tune

The fine-tune panel trains a new model from a parent model on the approved labels; 10% of them (at least 5) are held
out to score the new model against its parent. Training data is the new labels plus the base model's replay set
(recommended), plus the full base training set, or the new labels only.

**Give new labels more weight**: with a few new labels next to hundreds of replay (or full-set) frames, the new labels
are a small share of each epoch and change the model only a little. Tick this box to repeat each new label so that new
labels make up about a third of each epoch (each repeat is randomly transformed, like every training image). The
summary shows the repeat factor (e.g. "new labels x22") and the longer time estimate. Held-out frames are never
repeated. Not available with "New labels only". The new model's record notes the setting (`weight_new_labels`,
`repeat_new`).

## Tests

From the repo root, inside the `fintrack` environment (pytest imports the package from `src/`, no install needed):

```
python -m pytest
```

Qt tests run headless (`QT_QPA_PLATFORM=offscreen` is set by `tests/conftest.py`). Tests that need the base model
package, a GPU, or a long run are marked `model`, `gpu` and `slow`; skip them with e.g. `-m "not slow"`.

The end-to-end test runs a demo and a full annotation run on one real lab video with the base model (it needs the
base package and a video). It is skipped when either is missing:

```
set FINTRACK_BASE_PACKAGE=C:\path\to\zf_foundation_s4
set FINTRACK_E2E_VIDEO=C:\path\to\video.avi
python -m pytest tests/test_end_to_end.py
```

`FINTRACK_E2E_VIDEO` is optional (a default lab video is used when it exists). The video is only read; outputs go to
a temporary folder. Settings are kept in a temporary file during tests, never in your real settings.
