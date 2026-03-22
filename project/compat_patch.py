"""
FSDPModule 兼容补丁。

问题: torch.distributed.fsdp.FSDPModule 在 PyTorch 2.5.1 中已被移除，
但 trl 0.29.1 的 models/utils.py 仍然尝试导入它，导致：
    ImportError: cannot import name 'FSDPModule' from 'torch.distributed.fsdp'

修复: 在导入 trl 之前，将 FSDPModule mock 为 torch.distributed.fsdp.FullyShardedDataParallel，
这样 trl 的类型检查逻辑可以通过，同时不会触发实际使用（因为本项目只用单 GPU）。

使用方式: 在任何会导入 trl.trainer.* 的脚本中，最早 import 此补丁：
    import sys; sys.path.insert(0, ".")
    from compat_patch import apply; apply()
"""

import sys as _sys


def apply():
    """应用 FSDPModule 兼容补丁。必须在 import trl 之前调用。"""
    try:
        import torch.distributed.fsdp as fsdp_module
    except ImportError:
        return

    if not hasattr(fsdp_module, "FSDPModule"):
        from torch.distributed.fsdp import FullyShardedDataParallel
        fsdp_module.FSDPModule = FullyShardedDataParallel

    _sys.modules.setdefault("torch.distributed.fsdp", fsdp_module)
