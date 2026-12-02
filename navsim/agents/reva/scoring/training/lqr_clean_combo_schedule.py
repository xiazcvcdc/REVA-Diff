import math


def lr_factor(
    step, per_epoch, schedule_epochs=5, drop_after_epochs=0, late_lr_factor=1.0
):
    if step < 0 or per_epoch < 1 or schedule_epochs < 1 or drop_after_epochs < 0:
        raise ValueError("Invalid learning-rate schedule dimensions")
    if not math.isfinite(late_lr_factor) or not 0 < late_lr_factor <= 1:
        raise ValueError("late_lr_factor must be in(0,1]")
    if step < per_epoch:
        value = 0.1 + 0.9 * (step + 1) / per_epoch
    else:
        value = 0.1 + 0.9 * 0.5 * (
            1
            + math.cos(
                math.pi
                * min(
                    1.0, (step - per_epoch) / max(1, (schedule_epochs - 1) * per_epoch)
                )
            )
        )
    if drop_after_epochs and step >= drop_after_epochs * per_epoch:
        value *= late_lr_factor
    return value
