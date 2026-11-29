
import numpy as np
import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper


BASELINE_CHECKPOINT = (
    r"nnunet\nnUNet_results\Dataset501_MBHSeg25"
    r"\nnUNetTrainer__nnUNetPlans__2d\fold_0\checkpoint_best.pth"
)


class EDHWeightedFullInitTrainer(nnUNetTrainer):

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device('cuda')):
        super().__init__(
            plans, configuration, fold, dataset_json, device
        )
        self.initial_lr = 0.0001

    def initialize(self):
        if not self.was_initialized:
            super().initialize()

            checkpoint = torch.load(
                BASELINE_CHECKPOINT,
                map_location='cpu',
                weights_only=False
            )

            network = self.network

            if hasattr(network, '_orig_mod'):
                network = network._orig_mod

            network.load_state_dict(
                checkpoint['network_weights'],
                strict=True
            )

            del checkpoint

            self.print_to_log_file(
                "Successfully loaded complete baseline network weights, "
                "including segmentation heads."
            )

    def _build_loss(self):

        if self.label_manager.has_regions:
            raise RuntimeError(
                "EDHWeightedFullInitTrainer requires multiclass segmentation."
            )

        class_weights = torch.tensor(
            [1., 2., 1., 1., 1., 1.],
            dtype=torch.float32,
            device=self.device
        )

        loss = DC_and_CE_loss(
            {
                'batch_dice': self.configuration_manager.batch_dice,
                'smooth': 1e-5,
                'do_bg': False,
                'ddp': self.is_ddp
            },
            {'weight': class_weights},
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
