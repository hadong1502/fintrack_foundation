# fintrack

Desktop app for larval zebrafish pose estimation (12 keypoints: eyes, swim bladder, 9 tail points) on top of a
DeepLabCut model (zf_foundation shuffle 4):

- **Annotate**: load videos, adjust brightness/contrast for visibility, demo the model on single frames, run it on
  many videos and save the results.
- **Fine-tune**: add unseen videos, choose and label frames, review the labels, fine-tune the model.
- **Kinematics**: turn pose files into tail angles, lateral positions and velocities with simple formulas, and
  export them as CSV.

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

Keypoints are named as in the thesis: `p_eyeL`, `p_eyeR`, `p_sb` (swim bladder) and `p_t1` … `p_t9` (tail, tip
last). The three pinned rows at the top define the reference frame; you can edit them but not delete them:

| Row | Default | Meaning |
|---|---|---|
| `origin` | `p_sb` | the swim bladder |
| `v_ref` | `mid(p_eyeL, p_eyeR) - p_sb` | body axis, from the swim bladder toward the eyes |
| `v_inv` | `-v_ref` | body axis pointing toward the tail |

In family rows, `p_t[i]` is tail point i, `p_t[0]` is the swim bladder (`p_sb`) and `p_t[-1]` is `p_sb - v_inv`, the
head end of the body chain (the eye midpoint with the default frame).

### Formulas

Each row is `name = formula`. Names use letters, digits and underscores, start with a letter, and must not clash with
keypoints, functions or other rows. A row may use any other row, in any order; circular definitions are reported. A
**family** defines several members in one row with `for i = a..b`, using `[i]`, `[i-1]` and `[i+1]`; members are
used as `theta[6]` and exported as `theta_6`. Examples:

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

Functions (u, v vectors; p, q, a points; x a number):

| Function | Returns |
|---|---|
| `angle(u, v)` | signed angle from u to v, degrees in (−180, 180] |
| `mid(a, b, …)` | midpoint of two or more points |
| `dist(p, q)` | distance between two points (px) |
| `dist(p, v)` | distance from p to the axis along v through v's start (px, no sign) |
| `lateral(p, v)` | the same distance with a sign: + on the counter-clockwise side of v |
| `along(p, v)` | how far p lies along v's axis, from v's start (px) |
| `at(v, a)` | v moved to start at point a |
| `len(v)` | length of v (px) |
| `dot(u, v)` | dot product (px²) |
| `cross(u, v)` | cross product, + when v is counter-clockwise from u (px²) |
| `perp(v)` | v turned 90° counter-clockwise |
| `unit(v)` | v scaled to length 1 |
| `abs(x)` | absolute value |
| `rad(x)` | degrees to radians (deg/s to rad/s) |
| `smooth(x, n)` | centred rolling mean over n frames (default 5); empty neighbours are skipped and an empty frame stays empty |
| `vel(x)` | rate of change per second, using the file's frame rate (deg/s or px/s); an empty frame stays empty |
| `unwrap(x)` | an angle trace without the jumps at ±180° |
| `sum(f[a..b])` | per-frame sum of family members a to b (or `sum(x, y, …)` of numbers) |
| `mean(f[a..b])` | per-frame mean of family members a to b (or `mean(x, y, …)`) |
| `tmax(x)` | summary: largest value in the frame window |
| `tmin(x)` | summary: smallest value in the window |
| `tmean(x)` | summary: mean over the window |
| `tabsmax(x)` | summary: the value farthest from zero in the window, sign kept |
| `tvalue(x, frame)` | summary: the value at that frame number (empty if outside the window) |

`+ - * /` work as usual. `smooth` and `vel` unwrap angles first (in degrees, or in radians after `rad`), and the plot
shows angles unwrapped; `smooth(unwrap(a))` stays unwrapped. A frame where a
needed keypoint is missing gives an **empty** value (never 0) for every variable that uses it; summaries skip empty
frames. Under the plot, the tab says how many frames of each ticked file have missing keypoints (values that use them
are empty there, not interpolated), and each export's `.json` records that count as `frames_with_missing_keypoints`.

### Sign convention

Angles are in degrees, **counter-clockwise on screen positive** (fintrack accounts for image y pointing down);
`lateral` and `cross` follow the same rule. This is the **opposite** sign to the thesis's published values: compare
`theta_i` with −θ_i of the thesis. The inter-segment angle is indexed by tail segment, one higher than the thesis's
joint index: thesis φ_i = −`phi_(i+1)`, and `phi_1` is the first segment measured against the body axis (via
`p_t[-1]`). Velocities are in deg/s (the thesis code used rad/s), distances in px, time in ms. Each export's `.json`
states the sign convention.

### Sketch, trace plot and library

- **Sketch**: a drawn fish highlights what the selected row uses: points as dots, vectors as arrows, angles as arcs,
  perpendicular distances as dashed lines. The dropdown switches from the example pose to a ticked file at the trace
  cursor, turned so the swim bladder is in the centre and `v_ref` points up; **Member** picks the family member shown.
- **Trace plot**: the selected row over time for every ticked file (family members in distinct colours), with the
  frame window marked. The x axis is in frames or ms; moving the cursor moves the sketch. A summary shows as one number
  per file.
- **From library…** adds the lab's thesis variables as ordinary, editable rows: segmented tail angle `theta`, local
  segment angle `gamma`, inter-segment angle `phi` and cumulative angle `Phi` (each for i = 1..9), `Phi_tot`, tail
  length `L`, lateral tail position `D` (= `lateral(p_t[i], v_inv) / L`), mid-tail (tail4–6) and distal-tail (tail7–9)
  means, and angular velocities `vel(smooth(x, 5))`. Each entry shows how it maps to the thesis numbering and sign.

### Export and variable-set files

**Export** asks for a folder (the default output folder is suggested) and writes, for each ticked file:

- `<stem>_kinematics.csv`: columns `frame`, `time_ms`, `in_window` (1 inside the frame window, 0 outside) and one
  column per variable (family members as `name_i`).
- `<stem>_kinematics.json`: the formulas, reference frame, source pose file, fps, frame window, likelihood cut-off,
  units, sign convention and app version, so every number can be reproduced.

plus one `kinematics_summary.csv` with a row per file and a column per summary variable. Export is refused, with the
reason, while any row has an error. Old files are replaced only after all new ones are written.

**Save** and **Load** under the table write and read a `.fintrack-vars` file, to reuse a variable set in other
projects or share it. Rows this version doesn't understand load with their error shown.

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
