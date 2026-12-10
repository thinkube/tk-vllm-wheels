# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0
"""Import every compiled extension of the installed vLLM on this PyTorch.

The extensions differ between vLLM versions (vllm._C up to the move to
PyTorch's stable ABI, vllm._C_stable_libtorch and others after it), so each
one the wheel installed is imported by its own name. Run from outside the
vLLM source tree, so that the installed wheel is what imports.
"""
import importlib
import pathlib

import torch
import vllm

root = pathlib.Path(vllm.__file__).parent
modules = sorted(
    "vllm." + ".".join(p.relative_to(root).with_suffix("").with_suffix("").parts)
    for p in root.rglob("*.so")
)
if not modules:
    raise SystemExit(f"no compiled extension under {root}")
if not torch.cuda.is_available():
    raise SystemExit("no GPU visible: the extensions need CUDA to load")
for name in modules:
    importlib.import_module(name)
    print(f"  {name}")
print(f"vllm {vllm.__version__}: {len(modules)} extensions import on PyTorch "
      f"{torch.__version__} with {torch.cuda.get_device_name(0)}")
