"""Non-blocking batched actuation and epoch-based barge-in package."""

from actuation.batch_executor import BatchActuator, is_headless_cli_op
from actuation.epoch import EpochController, epoch_controller

__all__ = [
    "BatchActuator",
    "EpochController",
    "epoch_controller",
    "is_headless_cli_op",
]
