
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader


class EDHAwareDataLoader(nnUNetDataLoader):
    """
    EDH-aware patch sampler.

    If the selected case contains EDH (label 1), force
    foreground sampling from EDH coordinates.

    Otherwise, retain standard nnU-Net sampling.
    """

    def get_bbox(
        self,
        data_shape,
        force_fg,
        class_locations,
        overwrite_class=None,
        verbose=False
    ):

        edh_locations = class_locations.get(1, [])

        if len(edh_locations) > 0:
            return super().get_bbox(
                data_shape,
                force_fg=True,
                class_locations=class_locations,
                overwrite_class=1,
                verbose=verbose
            )

        return super().get_bbox(
            data_shape,
            force_fg=force_fg,
            class_locations=class_locations,
            overwrite_class=overwrite_class,
            verbose=verbose
        )
