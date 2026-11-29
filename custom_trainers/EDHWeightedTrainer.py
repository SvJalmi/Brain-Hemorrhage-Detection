
import numpy as np
import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper


class EDHWeightedTrainer(nnUNetTrainer):

    def _build_loss(self):

        if self.label_manager.has_regions:
            raise RuntimeError(
                "EDHWeightedTrainer expects a multiclass segmentation dataset."
            )

        # Class order:
        # 0 Background
        # 1 Epidural (EDH)
        # 2 Intraparenchymal
        # 3 Intraventricular
        # 4 Subarachnoid
        # 5 Subdural

        class_weights = torch.tensor(
            [1.0, 2.0, 1.0, 1.0, 1.0, 1.0],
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
            {
                'weight': class_weights
            },
            weight_ce=1,
            weight_dice=1,
            ignore_label=self.label_manager.ignore_label,
            dice_class=MemoryEfficientSoftDiceLoss
        )

        if self._do_i_compile():
            loss.dc = torch.compile(loss.dc)

        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()

            weights = np.array(
                [1 / (2 ** i) for i in range(len(deep_supervision_scales))]
            )

            if self.is_ddp and not self._do_i_compile():
                weights[-1] = 1e-6
            else:
                weights[-1] = 0

            weights = weights / weights.sum()

            loss = DeepSupervisionWrapper(loss, weights)

        return loss
