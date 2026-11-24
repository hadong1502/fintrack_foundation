# Prediction uses fintrack's own frame loop; fine-tuning uses DeepLabCut's training

DeepLabCut's video analysis reads raw files and returns only the best location per keypoint, but fintrack must apply
adjustment recipes and needs the score maps for the tail-chain search. So prediction is fintrack's own loop over
frames that calls DeepLabCut's model loading and inference functions. Training is different: DeepLabCut's training is
already proven on this model, so each fine-tune generates a temporary DeepLabCut project and calls it, instead of a
hand-written training loop. Considered: DeepLabCut analyze_videos on re-encoded videos (rejected: writes adjusted
copies, no score maps); a custom PyTorch training loop (rejected: re-implements augmentation and targets).
