# Modified for the SC + SR Go2 research port (YCCC-xcy, 2026).
# Copyright (c) 2026-2027 zh
"""
内容：
    把 Go2 SuperMimic 训练参数解析从统一入口收回本任务，入口只做任务识别。

用法：
    python scripts/train.py Unitree-Go2-SuperMimic-Flat --device cuda:0 --num-envs 4096
"""

from __future__ import annotations

import sys

import mjlab
import tyro

from .config.train_cfg import SuperMimicTrainConfig
from .rl import training


def train_main(task_id: str, arguments: list[str]) -> None:
    """运行 SC 的平地或粗糙地形训练。"""
    if task_id not in ("Unitree-Go2-SuperMimic-Flat","Unitree-Go2-SuperMimic-Rough"):
        raise ValueError(task_id)
    args = tyro.cli(
        SuperMimicTrainConfig, args=arguments, prog=f"{sys.argv[0]} {task_id}", config=mjlab.TYRO_FLAGS,
    )
    training.launch_training(task_id, args)
