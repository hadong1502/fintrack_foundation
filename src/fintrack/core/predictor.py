"""Predictor: runs a model package on recipe-adjusted frames. torch/DeepLabCut are imported lazily.

DeepLabCut builds the network and its input preprocessor; the forward pass and the decoding are ours, so score maps
are available and frames come from fintrack's own reader.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from fintrack.core.device import DeviceInfo, select_device
from fintrack.core.errors import ModelError
from fintrack.core.tailchain import global_decode
from fintrack.core.types import ModelInfo, Prediction, ScoreMaps

_N_KEYPOINTS = 12
_HEAD = "bodypart"


class Predictor:
    model: ModelInfo
    device: DeviceInfo
    batch_size: int

    def __init__(self, model: ModelInfo, device: str | None = None, batch_size: int = 4):
        self.model = model
        self.device = select_device(device)
        self.batch_size = max(1, int(batch_size))
        try:
            self._load()
        except Exception as err:
            raise ModelError(f"Cannot load model {model.name}: {err}") from err

    def _load(self) -> None:
        from deeplabcut.pose_estimation_pytorch.apis.utils import get_inference_runners
        from deeplabcut.pose_estimation_pytorch.config import read_config_as_dict

        pkg = self.model.path
        cfg = read_config_as_dict(str(pkg / "pytorch_config.yaml"))
        runner, _ = get_inference_runners(
            model_config=cfg,
            snapshot_path=str(pkg / "weights.pt"),
            max_individuals=1,
            num_bodyparts=_N_KEYPOINTS,
            num_unique_bodyparts=0,
            device=self.device.device,
        )
        net = runner.model
        net.to(self.device.device)
        net.eval()
        self._net = net
        self._preprocessor = runner.preprocessor

        head_cfg = cfg["model"]["heads"][_HEAD]
        pred_cfg = head_cfg.get("predictor", {})
        self._apply_sigmoid = bool(pred_cfg.get("apply_sigmoid", True))
        self._locref_std = float(pred_cfg.get("locref_std", 7.2801))
        strides = getattr(net, "_strides", None)
        if strides and _HEAD in strides:
            self._stride = float(strides[_HEAD])
        else:
            self._stride = float(net.backbone.stride) / float(net.heads[_HEAD].stride)

    def _check_identity(self, context: dict) -> None:
        """DLC's preprocessor reports its resize/pad/shift as context["offsets"] and ["scales"]; we cannot undo them."""
        offsets = np.asarray(context.get("offsets", (0, 0)), dtype=float)
        scales = np.asarray(context.get("scales", (1, 1)), dtype=float)
        if not (np.allclose(offsets, 0) and np.allclose(scales, 1)):
            raise ModelError(
                f"Model {self.model.name} preprocesses images with a resize, pad or offset "
                f"(offsets {offsets.tolist()}, scales {scales.tolist()}); fintrack cannot map its output back"
            )

    def predict(
        self,
        frames: Sequence[np.ndarray],
        return_scoremaps: bool = False,
        offset: tuple[float, float] = (0.0, 0.0),
    ) -> list[Prediction]:
        """Poses for frames already adjusted (and cropped); offset = crop origin, added to every coordinate.

        One offset applies to every frame in the call, so frames with different crops need separate calls.
        Raises ModelError if the model's preprocessing would resize, pad or shift the image.
        """
        import torch

        for f in frames:
            if f.ndim != 2 or f.dtype != np.uint8:
                raise ValueError(f"frames must be uint8 2D (H, W) arrays, got {f.dtype} {f.shape}")
        results: list[Prediction | None] = [None] * len(frames)
        if not frames:
            return []

        tensors = []
        for f in frames:
            rgb = np.stack([f, f, f], axis=-1)
            t, context = self._preprocessor(rgb, {})
            self._check_identity(context)
            tensors.append(t)

        # group indices of equal-shaped inputs, keeping order within a group
        groups: dict[tuple, list[int]] = {}
        for i, t in enumerate(tensors):
            groups.setdefault(tuple(t.shape), []).append(i)

        dev = self.device.device
        for idxs in groups.values():
            for s in range(0, len(idxs), self.batch_size):
                chunk = idxs[s : s + self.batch_size]
                batch = torch.cat([tensors[i] for i in chunk], dim=0).to(dev)
                with torch.inference_mode():
                    out = self._net(batch)[_HEAD]
                    hm = out["heatmap"]
                    hm = torch.sigmoid(hm) if self._apply_sigmoid else hm.clamp(0, 1)
                    b, _, h, w = hm.shape
                    loc = out["locref"].reshape(b, _N_KEYPOINTS, 2, h, w).permute(0, 1, 3, 4, 2)
                    loc = loc * self._locref_std
                hm_np = hm.float().cpu().numpy()
                loc_np = loc.float().cpu().numpy()
                for j, i in enumerate(chunk):
                    maps = ScoreMaps(hm_np[j], self._stride, loc_np[j], (float(offset[0]), float(offset[1])))
                    results[i] = Prediction(global_decode(maps), maps if return_scoremaps else None)
        return results  # type: ignore[return-value]


def batch_size_for(height: int, width: int, budget: int = 1_300_000, max_batch: int = 16) -> int:
    """max(1, min(max_batch, budget // (height * width)))."""
    raise NotImplementedError("implemented by ticket #12 task 2")
