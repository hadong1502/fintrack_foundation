# fintrack_foundation

fintrack is a desktop app that estimates the pose of larval zebrafish in videos with a DeepLabCut model, and lets a lab improve that model on its own recordings.

## Language

### Fish and poses

**Keypoint**:
One of the 12 named body points of a fish: eye_left, eye_right, swimbladder, tail1 to tail9 (tail9 at the tip).
_Avoid_: bodypart, landmark, marker

**Pose**:
The set of keypoint positions of one fish in one frame, each with a likelihood or a visible / not-visible state.

**Label**:
A pose placed or confirmed by a person on a frame, used to train or test a model.
_Avoid_: annotation (reserved for model output, see Annotation run), ground truth

### Models

**Model library**:
The collection of models fintrack can use: the base model and every fine-tuned model.

**Base model**:
The model fintrack ships with: zf_foundation shuffle 4. It is never changed.

**Fine-tuned model**:
A new model version made by training a parent model on new labels, together with the record of how it was made.
_Avoid_: retrained model, custom model

**Replay set**:
A fixed sample of the base model's own training frames that is mixed into fine-tuning so the model keeps working on the setups it already knows.

### Videos and frames

**Project**:
A folder holding one body of work: the videos it refers to, their adjustment recipes, chosen frames, labels, fine-tuned models and run history.

**Adjustment recipe**:
The per-video image settings (brightness, contrast, gamma, local contrast, invert, motion view, crop) applied to every frame when it is shown or given to a model. The video file itself is never changed.
_Avoid_: preprocessing, filter (reserved for output processing)

**Motion view**:
A frame with the video's static background removed, so debris disappears and the moving fish stands out.

**Auto-adjust**:
Choosing an adjustment recipe automatically, as the recipe under which the model is most confident about the fish on a few random frames.

### Workflows

**Fine-tuning workflow**:
Load new videos, adjust them, choose frames, label and review them, then train a fine-tuned model.

**Annotation workflow**:
Load videos, adjust them, set filters, check with a demo run, then run a model on many videos and save the poses.

**Frame selection**:
The list of frames chosen for labeling, from manual picks and auto-select.

**Auto-select**:
Proposing frames worth labeling automatically, added to the frame selection.

**Demo run**:
A trial prediction on the frame shown in the preview, displayed as an overlay and never saved.

**Annotation run**:
Running a model on chosen videos with their recipes and filters, writing pose files to a chosen output folder.
_Avoid_: analysis, inference run

**Filter**:
An option that changes or flags a model's output poses (for example a likelihood cut-off or a temporal smoother).

**Tail-chain search**:
Reading a model's output so that each tail keypoint is placed only near the previous one along the body, which keeps a tail point from jumping to a distant spot.
