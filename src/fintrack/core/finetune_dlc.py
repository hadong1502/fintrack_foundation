"""DeepLabCut side of fine-tuning: temporary project, dataset, training config and the training run.

deeplabcut is imported only inside the functions that need it (fintrack.core imports without it).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from fintrack.core.errors import ModelError
from fintrack.core.keypoints import KEYPOINTS
from fintrack.core.types import ModelInfo

SCORER = "fintrack"
SHUFFLE = 1
SEED = 42
MIN_BATCH2_GB = 10.0
# DeepLabCut's WeightInitialization wants a dataset name even with a customized checkpoint (research report Q2).
PLACEHOLDER_DATASET = "superanimal_quadruped"
_TASK, _DATE = "fintrack", "ft"
_LOGGER_NAME = "FintrackLogger"


def build_dlc_project(root: Path, folders: Sequence[str]) -> Path:
    """Write <root>/config.yaml for the labeled-data folders already under <root>/labeled-data; returns it."""
    from deeplabcut.utils import auxiliaryfunctions as af

    root = Path(root)
    cfg, _ruamel = af.create_config_template()
    cfg.update(
        Task=_TASK, scorer=SCORER, date=_DATE, multianimalproject=False, identity=None,
        project_path=str(root), engine="pytorch",
        video_sets={str(root / "videos" / f"{f}.avi"): {"crop": "0, 10, 0, 10"} for f in folders},
        bodyparts=list(KEYPOINTS), start=0, stop=1, numframes2pick=20,
        skeleton=[], skeleton_color="black", pcutoff=0.6, dotsize=8, alphavalue=0.7, colormap="rainbow",
        TrainingFraction=[0.95], iteration=0, default_net_type="resnet_50", default_augmenter="default",
        snapshotindex=-1, detector_snapshotindex=-1, batch_size=1, cropping=False,
        x1=0, x2=640, y1=277, y2=624, corner2move2=[50, 50], move2corner=True,
    )
    config = root / "config.yaml"
    af.write_config(str(config), cfg)
    return config


def _model_dir(config: Path, cfg: dict) -> Path:
    from deeplabcut.core.engine import Engine
    from deeplabcut.utils import auxiliaryfunctions as af

    return Path(config).parent / af.get_model_folder(cfg["TrainingFraction"][0], SHUFFLE, cfg, engine=Engine.PYTORCH)


def create_dataset(config: Path, heldout: set[tuple[str, str]]) -> Path:
    """Create the training dataset with `heldout` (folder, image) keys as the test split; returns the generated
    train/pytorch_config.yaml."""
    import deeplabcut
    from deeplabcut.core.engine import Engine
    from deeplabcut.generate_training_dataset import trainingsetmanipulation as tsm
    from deeplabcut.utils import auxiliaryfunctions as af

    config = Path(config)
    cfg = af.read_config(str(config))
    trainset_dir = config.parent / af.get_training_set_folder(cfg)
    trainset_dir.mkdir(parents=True, exist_ok=True)
    merged = tsm.merge_annotateddatasets(cfg, trainset_dir)  # exactly what create_training_dataset will merge
    keys = [(str(i[1]), str(i[2])) for i in merged.index]
    test_idx = [k for k, key in enumerate(keys) if key in heldout]
    train_idx = [k for k, key in enumerate(keys) if key not in heldout]
    if len(test_idx) != len(heldout):
        raise RuntimeError(f"{len(heldout) - len(test_idx)} held-out frames are not in the DeepLabCut project")
    if heldout & {keys[k] for k in train_idx}:
        raise RuntimeError("a held-out frame is in the training set")
    cfg["TrainingFraction"] = [round(len(train_idx) / (len(train_idx) + len(test_idx)), 2)]  # DeepLabCut's formula
    af.write_config(str(config), cfg)
    deeplabcut.create_training_dataset(
        str(config), Shuffles=[SHUFFLE], trainIndices=[train_idx], testIndices=[test_idx],
        userfeedback=False, net_type="resnet_50", engine=Engine.PYTORCH,
    )
    return _model_dir(config, cfg) / "train" / "pytorch_config.yaml"


def _cuda_total_memory_gb(device: str) -> float | None:
    """Total memory of the CUDA device in GB, None when unknown (test seam for training_batch_size)."""
    try:
        import torch

        return torch.cuda.get_device_properties(torch.device(device)).total_memory / 1e9
    except Exception:
        return None


def training_batch_size(device: str, parent_batch: int) -> int:
    """1 on cpu or a CUDA card under 10 GB, else parent_batch."""
    if not str(device).startswith("cuda"):
        return 1
    gb = _cuda_total_memory_gb(device)
    if gb is None or gb < MIN_BATCH2_GB:
        return 1
    return max(1, int(parent_batch))


def write_train_config(generated: Path, parent: ModelInfo, epochs: int, batch_size: int) -> dict:
    """Write the parent's pytorch_config edited for fine-tuning over `generated`; returns the config."""
    from deeplabcut.pose_estimation_pytorch.config import read_config_as_dict
    from deeplabcut.utils.auxiliaryfunctions import write_plainconfig

    from fintrack.core.finetune import FINAL_LEARNING_RATE, LEARNING_RATE

    generated = Path(generated)
    gen = read_config_as_dict(str(generated))
    cfg = read_config_as_dict(str(Path(parent.path) / "pytorch_config.yaml"))
    for key in ("project_path", "pose_config_path"):
        cfg["metadata"][key] = gen["metadata"][key]
    ts = cfg["train_settings"]
    ts["epochs"] = int(epochs)
    ts["batch_size"] = int(batch_size)
    ts["dataloader_workers"] = 0
    ts["seed"] = SEED
    ts["weight_init"] = {
        "dataset": PLACEHOLDER_DATASET,
        "with_decoder": True,
        "memory_replay": False,
        "conversion_array": list(range(len(KEYPOINTS))),
        "customized_pose_checkpoint": str(Path(parent.path) / "weights.pt"),
    }
    runner = cfg["runner"]
    runner["optimizer"] = {"type": "AdamW", "params": {"lr": LEARNING_RATE}}
    runner["scheduler"] = {
        "type": "LRListScheduler",
        "params": {"lr_list": [[FINAL_LEARNING_RATE]], "milestones": [max(1, int(0.8 * epochs))]},
    }
    runner["eval_interval"] = int(epochs) + 1  # never evaluate: the held-out frames are scored by us afterwards
    runner["snapshots"] = {"max_snapshots": 1, "save_epochs": int(epochs), "save_optimizer_state": False}
    cfg["logger"] = {"type": _LOGGER_NAME}
    write_plainconfig(str(generated), cfg)
    return cfg


_HOOKS: dict = {"on_step": None, "on_epoch": None}


def _register_logger() -> None:
    import torch
    from deeplabcut.pose_estimation_pytorch.runners.logger import LOGGER, BaseLogger, ImageLoggerMixin

    if LOGGER.get(_LOGGER_NAME) is not None:
        return

    @LOGGER.register_module
    class FintrackLogger(ImageLoggerMixin, BaseLogger):
        """Reports every training step and epoch to the hooks set by `train`."""

        def __init__(self, model=None, **kwargs):
            super().__init__(image_log_interval=None)
            self.model = model
            self.n_batches = 0
            self.epoch = 0
            self.step = 0

        def select_images_to_log(self, train, valid):  # called once by fit(): the epoch length
            self.n_batches = len(train)

        def log_images(self, inputs, outputs, targets, step):  # after every step, train and eval
            if not self.model.training:
                return
            if step != self.epoch:
                self.epoch, self.step = step, 0
            self.step += 1
            hook = _HOOKS["on_step"]
            if hook is not None:
                with torch.no_grad():
                    loss = float(self.model.get_loss(outputs, targets)["total_loss"])
                hook(self.epoch, self.step, self.n_batches, loss)

        def log(self, metrics, step=None):  # after each train (and eval) epoch
            hook = _HOOKS["on_epoch"]
            loss = metrics.get("losses/train.total_loss")
            if hook is not None and loss is not None:
                hook(int(step), float(loss))

        def log_config(self, config=None):
            pass

        def save(self):
            pass


def _install_extra_aug() -> None:
    """Honour data.train.zf_extra_aug of the parent config (DeepLabCut ignores unknown keys), as the lab train.py does."""
    import albumentations as A
    import deeplabcut.pose_estimation_pytorch.apis.train as dlc_train

    if getattr(dlc_train.build_transforms, "_zf", False):
        return
    orig = dlc_train.build_transforms

    def build_transforms(augs: dict):
        comp = orig(augs)
        extra = augs.get("zf_extra_aug")
        if not extra:
            return comp
        add = []
        if bc := extra.get("brightness_contrast"):
            add.append(
                A.RandomBrightnessContrast(brightness_limit=bc["brightness"], contrast_limit=bc["contrast"], p=bc["p"])
            )
        if g := extra.get("gamma"):
            add.append(A.RandomGamma(gamma_limit=(g["low"], g["high"]), p=g["p"]))
        if (b := extra.get("blur")) and b["p"] > 0:
            add.append(
                A.OneOf(
                    [A.GaussianBlur(blur_limit=(3, b["max_kernel"])), A.MotionBlur(blur_limit=(3, b["max_kernel"]))],
                    p=b["p"],
                )
            )
        ts = list(comp.transforms)
        pos = next((i for i, t in enumerate(ts) if isinstance(t, A.Normalize)), len(ts))
        ts[pos:pos] = add
        return A.Compose(
            ts, keypoint_params=comp.processors["keypoints"].params, bbox_params=comp.processors["bboxes"].params
        )

    build_transforms._zf = True
    dlc_train.build_transforms = build_transforms


def _close_root_logging() -> None:
    """DeepLabCut leaves a FileHandler on <model>/train/train.txt (it blocks removing the folder on Windows)."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        try:
            handler.close()
        finally:
            root.removeHandler(handler)


def train(
    config: Path,
    device: str,
    on_step: Callable[[int, int, int, float], None],
    on_epoch: Callable[[int, float], None],
) -> Path:
    """Run DeepLabCut training; on_step(epoch, step, steps_per_epoch, loss), on_epoch(epoch, loss). Returns the
    final snapshot path. Exceptions raised by the callbacks stop training and propagate."""
    try:
        from deeplabcut.pose_estimation_pytorch.apis.train import train_network
    except ImportError as exc:
        from importlib import metadata

        try:
            installed = metadata.version("deeplabcut")
        except metadata.PackageNotFoundError:
            installed = "no DeepLabCut"
        raise ModelError(f"Fine-tuning needs DeepLabCut 3.0.0rc3; this environment has {installed}.") from exc
    from deeplabcut.utils import auxiliaryfunctions as af

    config = Path(config)
    _register_logger()
    _install_extra_aug()
    _HOOKS.update(on_step=on_step, on_epoch=on_epoch)
    try:
        train_network(str(config), shuffle=SHUFFLE, trainingsetindex=0, device=device)
    finally:
        _HOOKS.update(on_step=None, on_epoch=None)
        _close_root_logging()
    snapshots = sorted((_model_dir(config, af.read_config(str(config))) / "train").glob("snapshot-*.pt"))
    if not snapshots:
        raise RuntimeError("DeepLabCut training finished without writing a snapshot")
    return snapshots[-1]
