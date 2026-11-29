
import pickle
from pathlib import Path

import numpy as np
import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper

from batchgenerators.dataloading.single_threaded_augmenter import (
    SingleThreadedAugmenter
)

from custom_trainers.EDHAwareDataLoader import EDHAwareDataLoader
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader


BASELINE_CHECKPOINT = (
    r"nnunet\nnUNet_results\Dataset501_MBHSeg25"
    r"\nnUNetTrainer__nnUNetPlans__2d\fold_0\checkpoint_best.pth"
)


class EDHAwareFullInitTrainer(nnUNetTrainer):

    def __init__(
        self,
        plans,
        configuration,
        fold,
        dataset_json,
        device=torch.device("cuda")
    ):
        super().__init__(
            plans, configuration, fold, dataset_json, device
        )

        self.initial_lr = 0.0001

    # --------------------------------------------------
    # COMPLETE BASELINE CHECKPOINT INITIALIZATION
    # --------------------------------------------------

    def initialize(self):

        if not self.was_initialized:

            super().initialize()

            checkpoint = torch.load(
                BASELINE_CHECKPOINT,
                map_location="cpu",
                weights_only=False
            )

            network = self.network

            if hasattr(network, "_orig_mod"):
                network = network._orig_mod

            network.load_state_dict(
                checkpoint["network_weights"],
                strict=True
            )

            del checkpoint

            self.print_to_log_file(
                "Loaded complete baseline network weights, "
                "including segmentation heads."
            )

    # --------------------------------------------------
    # EDH-WEIGHTED LOSS
    # --------------------------------------------------

    def _build_loss(self):

        if self.label_manager.has_regions:
            raise RuntimeError(
                "EDHAwareFullInitTrainer requires multiclass segmentation."
            )

        class_weights = torch.tensor(
            [1., 2., 1., 1., 1., 1.],
            dtype=torch.float32,
            device=self.device
        )

        loss = DC_and_CE_loss(
            {
                "batch_dice": self.configuration_manager.batch_dice,
                "smooth": 1e-5,
                "do_bg": False,
                "ddp": self.is_ddp
            },
            {"weight": class_weights},
            weight_ce=1,
            weight_dice=1,
            ignore_label=self.label_manager.ignore_label,
            dice_class=MemoryEfficientSoftDiceLoss
        )

        if self._do_i_compile():
            loss.dc = torch.compile(loss.dc)

        if self.enable_deep_supervision:

            scales = self._get_deep_supervision_scales()

            weights = np.array([
                1 / (2 ** i) for i in range(len(scales))
            ])

            if self.is_ddp and not self._do_i_compile():
                weights[-1] = 1e-6
            else:
                weights[-1] = 0

            weights = weights / weights.sum()

            loss = DeepSupervisionWrapper(loss, weights)

        return loss

    # --------------------------------------------------
    # EDH-AWARE TRAINING DATALOADERS
    # --------------------------------------------------

    def get_dataloaders(self):

        if self.dataset_class is None:

            from nnunetv2.utilities.utils import infer_dataset_class

            self.dataset_class = infer_dataset_class(
                self.preprocessed_dataset_folder
            )

        patch_size = self.configuration_manager.patch_size

        deep_supervision_scales = (
            self._get_deep_supervision_scales()
        )

        (
            rotation_for_DA,
            do_dummy_2d_data_aug,
            initial_patch_size,
            mirror_axes,
        ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        # Training augmentation pipeline
        tr_transforms = self.get_training_transforms(
            patch_size,
            rotation_for_DA,
            deep_supervision_scales,
            mirror_axes,
            do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions
            if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label
        )

        # Validation augmentation pipeline
        val_transforms = self.get_validation_transforms(
            deep_supervision_scales,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions
            if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label
        )

        # Existing fold split
        dataset_tr, dataset_val = self.get_tr_and_val_datasets()

        metadata_dir = Path(self.preprocessed_dataset_folder)

        # Identify EDH-positive training cases
        edh_positive = []

        for case_id in dataset_tr.identifiers:

            with open(metadata_dir / f"{case_id}.pkl", "rb") as f:
                metadata = pickle.load(f)

            locations = metadata["class_locations"].get(1, [])

            if len(locations) > 0:
                edh_positive.append(case_id)

        n = len(dataset_tr.identifiers)
        n_edh = len(edh_positive)

        if n != 107 or n_edh != 12:

            raise RuntimeError(
                f"Unexpected fold-0 training split: "
                f"{n} cases, {n_edh} EDH-positive cases."
            )

        # 70% uniform sampling + 30% EDH-positive oversampling
        probabilities = np.array(
            [
                0.7 / n + (
                    0.3 / n_edh
                    if case_id in edh_positive else 0
                )
                for case_id in dataset_tr.identifiers
            ],
            dtype=np.float64
        )

        probabilities /= probabilities.sum()

        self.print_to_log_file(
            f"EDH-aware sampling: {n} training cases, "
            f"{n_edh} EDH-positive cases."
        )

        edh_probability = probabilities[
            [
                case_id in edh_positive
                for case_id in dataset_tr.identifiers
            ]
        ].sum()

        self.print_to_log_file(
            "Expected EDH-positive case selection: "
            f"{edh_probability:.4f}"
        )

        # Custom EDH-aware training loader
        dl_tr = EDHAwareDataLoader(
            dataset_tr,
            self.batch_size,
            initial_patch_size,
            patch_size,
            self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=probabilities,
            pad_sides=None,
            transforms=tr_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling
        )

        # Original validation loader - unchanged
        dl_val = nnUNetDataLoader(
            dataset_val,
            self.batch_size,
            patch_size,
            patch_size,
            self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None,
            pad_sides=None,
            transforms=val_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling
        )

        # Windows compatibility:
        # Single-threaded augmentation avoids multiprocessing
        # pickling conflicts with the custom EDH-aware loader.
        allowed_num_processes = 0

        if allowed_num_processes == 0:

            mt_gen_train = SingleThreadedAugmenter(
                dl_tr, None
            )

            mt_gen_val = SingleThreadedAugmenter(
                dl_val, None
            )

        # Initialize both generators
        _ = next(mt_gen_train)
        _ = next(mt_gen_val)

        self.print_to_log_file(
            "Training and validation dataloaders initialized "
            "using single-threaded augmentation."
        )

        return mt_gen_train, mt_gen_val
