
import numpy as np
import torch

from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper

from custom_trainers.EDHAwareFullInitTrainer import (
    EDHAwareFullInitTrainer
)


class EDHClassWeightedDiceLoss(MemoryEfficientSoftDiceLoss):

    def __init__(self, class_weights, **kwargs):
        super().__init__(**kwargs)
        self.register_buffer(
            "class_weights",
            torch.as_tensor(class_weights, dtype=torch.float32)
        )

    def forward(self, x, y, loss_mask=None):

        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)

        axes = tuple(range(2, x.ndim))

        with torch.no_grad():
            if x.ndim != y.ndim:
                y = y.view((y.shape[0], 1, *y.shape[1:]))

            if x.shape == y.shape:
                y_onehot = y.to(torch.float32)
            else:
                y_onehot = torch.zeros(
                    x.shape, device=x.device, dtype=torch.float32
                )
                y_onehot.scatter_(1, y.long(), 1)

            if not self.do_bg:
                y_onehot = y_onehot[:, 1:]

            sum_gt = (
                y_onehot.sum(axes, dtype=torch.float32)
                if loss_mask is None
                else (y_onehot * loss_mask).sum(
                    axes, dtype=torch.float32
                )
            )

        if not self.do_bg:
            x = x[:, 1:]

        if loss_mask is None:
            intersect = (x * y_onehot).sum(axes, dtype=torch.float32)
            sum_pred = x.sum(axes, dtype=torch.float32)
        else:
            intersect = (
                x * y_onehot * loss_mask
            ).sum(axes, dtype=torch.float32)
            sum_pred = (x * loss_mask).sum(
                axes, dtype=torch.float32
            )

        if self.batch_dice:
            if self.ddp:
                from nnunetv2.training.loss.dice import AllGatherGrad

                intersect = AllGatherGrad.apply(intersect).sum(
                    0, dtype=torch.float32
                )
                sum_pred = AllGatherGrad.apply(sum_pred).sum(
                    0, dtype=torch.float32
                )
                sum_gt = AllGatherGrad.apply(sum_gt).sum(
                    0, dtype=torch.float32
                )

            intersect = intersect.sum(0, dtype=torch.float32)
            sum_pred = sum_pred.sum(0, dtype=torch.float32)
            sum_gt = sum_gt.sum(0, dtype=torch.float32)

        dice = (
            2 * intersect + self.smooth
        ) / (
            sum_gt + sum_pred + float(self.smooth)
        ).clamp_min(1e-8)

        weights = self.class_weights.to(
            device=dice.device, dtype=dice.dtype
        )

        return -(
            (dice * weights).sum(dim=-1) / weights.sum()
        ).mean()


class EDHWeightedDiceTrainer(EDHAwareFullInitTrainer):

    def _build_loss(self):

        if self.label_manager.has_regions:
            raise RuntimeError(
                "This trainer requires multiclass segmentation."
            )

        ce_weights = torch.tensor(
            [1., 3., 1., 1., 1., 1.],
            dtype=torch.float32,
            device=self.device
        )

        dice_weights = [3., 1., 1., 1., 1.]

        loss = DC_and_CE_loss(
            {
                "batch_dice": self.configuration_manager.batch_dice,
                "smooth": 1e-5,
                "do_bg": False,
                "ddp": self.is_ddp,
                "class_weights": dice_weights
            },
            {"weight": ce_weights},
            weight_ce=1,
            weight_dice=1,
            ignore_label=self.label_manager.ignore_label,
            dice_class=EDHClassWeightedDiceLoss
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
