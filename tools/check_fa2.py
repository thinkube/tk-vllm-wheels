# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0
"""Run one FlashAttention 2 call of the installed vLLM on this machine's GPU.

The call the vision encoders and the FLASH_ATTN backend make. It fails with
"the provided PTX was compiled with an unsupported toolchain" when the wheel
has no FA2 code for this GPU and the driver cannot compile the wheel's PTX.
The result is compared with PyTorch's own attention.
"""
import torch
from vllm.vllm_flash_attn import flash_attn_varlen_func

torch.manual_seed(0)
q, k, v = (torch.randn(64, 4, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3))
cu = torch.tensor([0, 64], device="cuda", dtype=torch.int32)
out = flash_attn_varlen_func(q, k, v, max_seqlen_q=64, cu_seqlens_q=cu, max_seqlen_k=64,
                             cu_seqlens_k=cu, fa_version=2)
ref = torch.nn.functional.scaled_dot_product_attention(
    q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)).transpose(0, 1)
err = (out.float() - ref.float()).abs().max().item()
if err > 2e-2:
    raise SystemExit(f"FA2 differs from PyTorch's attention by {err}")
major, minor = torch.cuda.get_device_capability()
print(f"FA2 runs on {torch.cuda.get_device_name(0)} (sm_{major}{minor}); "
      f"largest difference from PyTorch's attention {err:.4f}")
