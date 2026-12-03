# fintrack

Desktop app for larval zebrafish pose estimation (12 keypoints: eyes, swim bladder, 9 tail points) on top of a
DeepLabCut model (zf_foundation shuffle 4):

- **Annotate**: load videos, adjust brightness/contrast for visibility, demo the model on single frames, run it on
  many videos and save the results.
- **Fine-tune**: add unseen videos, choose and label frames, review the labels, fine-tune the model.
- **Kinematics**: turn pose files into tail angles, lateral positions and velocities with simple formulas, and
  export them as CSV.

Status: in development.

Getting started takes five steps: [get the code](#get-the-code), [install fintrack](#install),
[download the model](#download-the-base-model-and-training-data), [start it](#first-start) and
[import the model](#import-the-base-model). Then follow [A typical session](#a-typical-session).

## Demo run 

https://github.com/user-attachments/assets/ee86fd0a-884a-483c-a3c1-e6d4400d7c83



## Requirements

- Windows 10 or 11.
- [Anaconda](https://www.anaconda.com/download) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html).
- About 10 GB of free disk space: the environment, plus 3 GB for the model and training data.
- Optional: an NVIDIA GPU with an up-to-date driver. Without one, fintrack runs on the CPU (slower).

## Get the code

Clone it with git:

```
git clone https://github.com/hadong1502/fintrack_foundation.git
```

or, on the GitHub page, click **Code → Download ZIP** and extract it. In this README, "the fintrack folder" means the
folder that holds `README.md`, `src/` and `tests/`. Its full path must contain only plain (ASCII) characters, with no
accents and no other special characters.

## Install

fintrack runs in its own conda environment called `fintrack`, separate from your other DeepLabCut environments.
Open an **Anaconda Prompt**, go to the fintrack folder (`cd fintrack_foundation`) and run this once:

```
conda env create -f environment.yml
```

This one command creates the environment and installs fintrack into it. It takes a while: it downloads DeepLabCut
and PyTorch.

Notes:

- To update fintrack: get the new version (`git pull`, or download the ZIP again), then run `pip install -e .` in the
  fintrack folder with the environment active (`conda activate fintrack`); this update step is needed only when the
  update changes fintrack's requirements or commands, since code changes take effect without it.
- **Do not upgrade DeepLabCut.** The environment pins DeepLabCut `3.0.0rc3`; fine-tuning relies on that version's
  internals. With another version, fine-tuning stops with the message "Fine-tuning needs DeepLabCut 3.0.0rc3".

## Download the base model and training data

The model and its labelled training data are not in this repository. Download them (about 3 GB) here:

**[fintrack_zf_foundation_s4_model_and_data.zip](https://drive.google.com/file/d/1yRJToaKL62TxRQz8a7t_WqeHV77lxDBq/view?usp=sharing)**

Extract the zip **into the fintrack folder**, so that you get:

```text
fintrack_foundation/
├── README.md, src/, tests/, ...
├── models/base/zf_foundation_s4/          the base model, including its replay set (400 labelled frames)
└── data/zf_foundation-zfpose-2026-11-19/  the full labelled training set (1908 frames), only for fine-tuning
```

Both folders are ignored by git, so updating fintrack with `git pull` leaves them alone. The zip's own
`README_DATA.md` repeats these steps.

> **Note:** step 3 in the zip's `README_DATA.md` (`FINTRACK_BASE_PACKAGE`) is only for developers who run the
> automated tests. If you just use the app, skip it. The tests also find the model in `models/base/zf_foundation_s4`
> without it.

## First start

In an Anaconda Prompt:

```
conda activate fintrack
fintrack
```

(`python -m fintrack` does the same; [Desktop shortcut](#desktop-shortcut) lets you start it with a double-click.) A
start dialog asks you to create a **New project…** (choose an empty folder; fintrack keeps the project's settings,
labels and run history there) or to **Open project…**. The window has five tabs: **Annotate**, **Fine-tune**,
**Models**, **Settings** and **Kinematics**. The status bar at the bottom shows which device (GPU or CPU) fintrack
is using.

## Import the base model

fintrack needs the base model once per computer:

1. Open the **Models** tab.
2. Click **Import folder…** and choose `models/base/zf_foundation_s4` in the fintrack folder. **Import package…**
   takes a `.zip` of a model instead.
3. The imported model becomes the default model. fintrack keeps its own copy, so you could delete the extracted
   folder afterwards, but keep it if you want to run the tests.

Fine-tuning has three choices of training data, and all three work after this import:
- **Replay set**: comes inside the model.
- **Full base training set**: fintrack finds it in `data/zf_foundation-zfpose-2026-11-19` automatically. If you
  keep that folder somewhere else, set **Settings → Full base training set folder** to it.
- **New labels only**: uses only your own labels.

## A typical session

1. **Annotate** tab: **Add videos…** to the project, and tick the ones to work on.
   - Adjust brightness and contrast if the fish is hard to see (**Auto-adjust** suggests settings).
   - Click **Demo run** to check the model on the current frame.
   - Click **Run…**, choose an output folder, and fintrack annotates every ticked video. See
     [Annotate outputs](#annotate-outputs).
2. **Fine-tune** tab, when the model makes mistakes on your videos:
   - Choose frames (**Add frame** or **Auto-select**), then **Label frames**.
   - Check them in **Review labels**.
   - Click **Start fine-tune**. The new model appears in the **Models** tab; set it as the default to use it.
   See [Review labels](#review-labels) and [Fine-tune](#fine-tune).
3. **Kinematics** tab: tick the pose files from your annotation runs, or **Add pose file…** for DeepLabCut files
   made elsewhere.
   - Add variables with **From library…** (tail angles, lateral position, velocities…) or type your own formulas.
   - Check the traces and the fish sketch.
   - Click **Export**. See [Kinematics](#kinematics).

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
  fine-tuning with "full" training data. Leave it empty to use the downloaded set in
  `data/zf_foundation-zfpose-2026-11-19` (or, on the lab's computers, the base model's original project); set it
  only if you keep the training set somewhere else.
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

## Kinematics

The **Kinematics** tab (the last tab) computes variables such as tail angles from pose files. Pose files are on the
left, the fish sketch in the middle, the variable table on the right, and the trace plot and **Export** along the
bottom. Your variable set and pose-file list are saved with the project automatically.

### Pose files

- Every project video with a successful annotation run is listed, using its `<video>_fintrack.h5`. The latest run is
  used by default; the dropdown on the row picks an older run of the same video.
- **Add pose file…** adds a DeepLabCut single-animal `.h5` or `.csv` made outside fintrack (it must have all 12
  keypoints). Its frame rate comes from a matching fintrack `.json` or project video; otherwise fintrack asks once and
  remembers it. **Remove** takes an added file off the list without deleting it from disk.
- Tick the files to preview and export. **Window** sets an optional start and end frame (inclusive); summaries cover
  only that window. Without it the whole recording is used.
- **Cut-off** (added files only, off by default) treats points below that likelihood as missing. Points from
  annotation runs are used as they are, including gap-filled points (likelihood 0.0).
- A moved or deleted file shows as **missing**; **Relocate** points fintrack at its new place.

### Reference frame and keypoints

Keypoints are named `p_eyeL`, `p_eyeR` (left and right eye), `p_sb` (swim bladder) and `p_t1` … `p_t9` (tail, tip
last). The three pinned rows at the top define the reference frame; you can edit them but not delete them:

| Row | Default | Meaning |
|---|---|---|
| `origin` | `p_sb` | the swim bladder |
| `v_ref` | `mid(p_eyeL, p_eyeR) - p_sb` | body axis, from the swim bladder toward the eyes |
| `v_inv` | `-v_ref` | body axis pointing toward the tail |

In family rows, `p_t[i]` is tail point i, `p_t[0]` is the swim bladder (`p_sb`) and `p_t[-1]` is `p_sb - v_inv`, the
head end of the body chain (the eye midpoint with the default frame).

### Formulas

The variable table has the columns **Name** (your own words for the row, free text), **Formula**, **Status**,
**Type**, **Unit** and **Note** (free text). Name and Note are only for you and travel with the row (project, Save,
Load, Export); the formula is what is computed. The **?** button next to the table buttons lists every function with an
example.

Each formula row is `name = formula`. Names use letters, digits and underscores, start with a letter, and must not
clash with keypoints, functions or other rows. A row may use any other row, in any order; circular definitions are
reported. A **family** defines several members in one row with `for i = a..b`, using `[i]`, `[i-1]` and `[i+1]`;
members are used as `theta[6]` and exported as `theta_6`. Examples:

```formulas
theta[i] = angle(v_inv, p_t[i] - p_sb) for i = 1..9
gamma[i] = angle(v_inv, p_t[i] - p_t[i-1]) for i = 1..9
side9 = lateral(p_t9, v_inv)
theta_mid = mean(theta[4..6])
dtheta6 = vel(smooth(theta[6], 5))
peak6 = tmax(theta[6])
```

Every value is a **point**, a **vector** or a **number** (an angle is a number in degrees; a **summary** is one
number per file). Point − point gives a vector, point + vector a point, vector × number a vector; point + point is an
error (use `mid`). A vector remembers its start: `p - q` starts at `q`. Formulas are checked as you type: each row
shows ✓ or the error in plain words, its type and its unit. Rows with errors are skipped in the preview and block
Export. Formulas are read by fintrack's own parser and never run as code, so loading a labmate's file is safe.

Functions (u and v are vectors; p, q and a are points; x is a number; the examples use `theta` and `phi` from the
library):

| Function | Returns | Example |
|---|---|---|
| `angle(u, v)` | the angle from u to v in degrees, between −180 and 180; counter-clockwise on screen is positive | `a6 = angle(v_inv, p_t6 - p_sb)` |
| `mid(a, b, …)` | the point halfway between two or more points | `eyes = mid(p_eyeL, p_eyeR)` |
| `dist(p, q)` | the distance between two points in px; dist(p, v) is the distance from p to the line along v, never negative | `d9 = dist(p_sb, p_t9)` |
| `lateral(p, v)` | how far p sits to the side of the line along v, in px: positive on the counter-clockwise side | `side9 = lateral(p_t9, v_inv)` |
| `along(p, v)` | how far p lies along the line of v, measured from where v starts (px) | `ahead9 = along(p_t9, v_inv)` |
| `at(v, a)` | the same vector v, moved to start at point a | `axis6 = at(v_inv, p_t6)` |
| `len(v)` | the length of v (px) | `seg1 = len(p_t1 - p_sb)` |
| `dot(u, v)` | the dot product of u and v (px²) | `push9 = dot(v_inv, p_t9 - p_sb)` |
| `cross(u, v)` | the cross product of u and v (px²), positive when v points counter-clockwise from u | `turn9 = cross(v_inv, p_t9 - p_sb)` |
| `perp(v)` | v turned a quarter turn (90°) counter-clockwise | `side_axis = perp(v_inv)` |
| `unit(v)` | v stretched or shrunk to length 1, pointing the same way | `dir = unit(v_inv)` |
| `abs(x)` | x without its sign (zero or more) | `size6 = abs(theta[6])` |
| `rad(x)` | x changed from degrees to radians (or from deg/s to rad/s) | `theta6_rad = rad(theta[6])` |
| `smooth(x, n)` | x averaged over n neighbouring frames, centred on each frame (5 if n is left out); empty neighbours are skipped and an empty frame stays empty | `theta6_smooth = smooth(theta[6], 5)` |
| `vel(x)` | how fast x changes per second, using the file's frame rate (deg/s or px/s); an empty frame stays empty | `dtheta6 = vel(smooth(theta[6], 5))` |
| `unwrap(x)` | an angle over time without the jumps at ±180° | `theta6_unwrapped = unwrap(theta[6])` |
| `sum(f[a..b])` | the members a to b of family f added up in each frame (or sum(x, y, …) of numbers) | `Phi_tot = sum(phi[2..9])` |
| `mean(f[a..b])` | the average of members a to b of family f in each frame (or mean(x, y, …)) | `theta_mid = mean(theta[4..6])` |
| `tmax(x)` | one number per file: the largest value in the frame window | `peak6 = tmax(theta[6])` |
| `tmin(x)` | one number per file: the smallest value in the frame window | `low6 = tmin(theta[6])` |
| `tmean(x)` | one number per file: the average over the frame window | `avg6 = tmean(theta[6])` |
| `tabsmax(x)` | one number per file: the value farthest from zero in the frame window, sign kept | `biggest6 = tabsmax(theta[6])` |
| `tvalue(x, frame)` | one number per file: the value at that frame number (empty if the frame is outside the window) | `theta6_at_100 = tvalue(theta[6], 100)` |

`+ - * /` work as usual. `smooth` and `vel` unwrap angles first (in degrees, or in radians after `rad`), and the plot
shows angles unwrapped; `smooth(unwrap(a))` stays unwrapped. A frame where a
needed keypoint is missing gives an **empty** value (never 0) for every variable that uses it; summaries skip empty
frames. Under the plot, the tab says how many frames of each ticked file have missing keypoints (values that use them
are empty there, not interpolated), and each export's `.json` records that count as `frames_with_missing_keypoints`.

### Units and signs

Angles are in degrees, **counter-clockwise on screen positive** (fintrack accounts for image y pointing down);
`lateral` and `cross` follow the same rule. Velocities are in deg/s, distances in px, time in ms. Each export's `.json`
states the sign convention.

**Comparing with the thesis.** The thesis's published angles and positions have the **opposite** sign: compare
`theta_i` with −θ_i of the thesis. The inter-segment angle is indexed by tail segment, one higher than the thesis's
joint index: thesis φ_i = −`phi_(i+1)`, and `phi_1` is the first segment measured against the body axis (via
`p_t[-1]`). The thesis code gave angular velocities in rad/s; use `rad(...)` or multiply by π/180 to compare.

### Sketch, trace plot and library

- **Sketch**: a drawn fish highlights what the selected row uses: points as dots, vectors as arrows, angles as arcs,
  perpendicular distances as dashed lines. The dropdown switches from the example pose to a ticked file at the trace
  cursor, turned so the swim bladder is in the centre and `v_ref` points up; **Member** picks the family member shown.
  - **+ / − / Fit** zoom in, zoom out and fit the fish (the mouse wheel zooms, dragging pans, double-click fits).
  - **Key** shows or hides the key that explains the symbols on the sketch.
  - **Hover** over a part of the fish or an entry of the key to highlight it; a tooltip names it.
- **Trace plot**: the selected row over time for every ticked file (family members in a colour gradient), with the
  frame window marked. The x axis is in frames or ms; moving the cursor moves the sketch. A summary shows as one number
  per file.
  - **Palette** chooses the colour gradient (or "distinct" colours); **Background** switches between white and black.
  - **Save plot…** writes the plot, with its legend, as PNG, SVG or PDF and says where it was saved or why it could not be.
  - The **legend panel** beside the plot lists every curve and scrolls when it is long.
- **From library…** adds common tail variables as ordinary, editable rows: segmented tail angle `theta`, local
  segment angle `gamma`, inter-segment angle `phi` and cumulative tail angle `Phi` (each for i = 1..9), `Phi_tot`,
  tail length `L`, lateral tail position `D` (= `lateral(p_t[i], v_inv) / L`), mid-tail (tail points 4–6) and
  distal-tail (7–9) averages, and angular velocities `vel(smooth(x, 5))`. Each entry shows its Name, its formula rows
  and a one-sentence Note; the Name and Note fill the new row's Name and Note.

### Export and variable-set files

**Export** asks for a folder (the default output folder is suggested) and writes, for each ticked file:

- `<stem>_kinematics.csv`: columns `frame`, `time_ms`, `in_window` (1 inside the frame window, 0 outside) and one
  column per variable (family members as `name_i`).
- `<stem>_kinematics.json`: the formulas, reference frame, source pose file, fps, frame window, likelihood cut-off,
  units, sign convention and app version, so every number can be reproduced.

plus, once per export:

- `kinematics_variables.csv`: one row per variable with the columns `name` (the row's Name), `variable`, `formula`
  (the full row), `type`, `unit` and `note`.
- `kinematics_variables.fintrack-vars`: the same variable set, which **Load** reads back.
- `kinematics_summary.csv`: a row per file and a column per summary variable.

Export is refused, with the reason, while any row has an error. Old files are replaced only after all new ones are
written.

**Save** and **Load** under the table write and read a `.fintrack-vars` file, to reuse a variable set in other
projects or share it, Names and Notes included. Rows this version doesn't understand load with their error
shown.

## Tests

From the repo root, inside the `fintrack` environment (pytest imports the package from `src/`, no install needed):

```
python -m pytest
```

Qt tests run headless (`QT_QPA_PLATFORM=offscreen` is set by `tests/conftest.py`). Tests that need the base model
package, a GPU, or a long run are marked `model`, `gpu` and `slow`; skip them with e.g. `-m "not slow"`.

The end-to-end test runs a demo and a full annotation run on one real lab video with the base model (it needs the
base package and a video). It is skipped when either is missing. The tests look for the base package in
`models/base/zf_foundation_s4` first; set `FINTRACK_BASE_PACKAGE` only if you keep it somewhere else:

```
set FINTRACK_BASE_PACKAGE=C:\path\to\fintrack_foundation\models\base\zf_foundation_s4
set FINTRACK_E2E_VIDEO=C:\path\to\video.avi
python -m pytest tests/test_end_to_end.py
```

`FINTRACK_E2E_VIDEO` is optional (a default lab video is used when it exists). The video is only read; outputs go to
a temporary folder. Settings are kept in a temporary file during tests, never in your real settings.
