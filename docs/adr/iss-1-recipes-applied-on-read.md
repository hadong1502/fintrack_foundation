# Adjustment recipes are applied when frames are read, never written as new videos

Brightness, contrast and the other image settings are stored per video as an adjustment recipe and applied to each
frame as it is read for preview, labeling, demo runs, annotation runs and fine-tuning. Writing adjusted copies (the
lab's earlier approach) doubled disk use and had to be redone for every change; applying a recipe costs a few
milliseconds per frame. Only frames chosen for labeling are saved (adjusted), because DeepLabCut training reads image
files. All coordinates stay in original video pixels even when a recipe crops.
