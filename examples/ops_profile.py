"""Profile parallel forward/backward and autoregressive RAM attention with Nsight Compute."""

import argparse

import torch

from ramnet_ops import random_access_memory_attention


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dtype', choices=('float32', 'float16', 'bfloat16'), default='float16')
    parser.add_argument('--seq-len', type=int, default=1024)
    parser.add_argument('--top-k', type=int, choices=(4, 8, 16, 32, 64, 128), default=8)
    parser.add_argument('--channels', type=int, choices=(32, 64, 128), default=64)
    args = parser.parse_args()
    if args.seq_len < 32 or args.seq_len % 32:
        parser.error('--seq-len must be a positive multiple of 32.')

    torch.manual_seed(0)
    B, T, H, U, P, C = 2, args.seq_len, 4, 4, 4, args.channels
    A = P ** U
    dtype = getattr(torch, args.dtype)
    w_addr = torch.randn(B, T, H, U, P, device='cuda', dtype=dtype, requires_grad=True)
    r_addr = torch.randn_like(w_addr, requires_grad=True)
    values = torch.randn(B, T, H, C, device='cuda', dtype=dtype, requires_grad=True)
    gamma = torch.zeros(B, T, H, device='cuda', dtype=dtype, requires_grad=True)
    # State and state gradients use the CUDA accumulation dtype.
    init_slot = torch.zeros(B, H, A, C, device='cuda', dtype=torch.float32, requires_grad=True)
    init_mass = torch.full((B, H, A), 1 / A, device='cuda', dtype=torch.float32, requires_grad=True)
    inputs = (w_addr, r_addr, values, gamma, init_slot, init_mass)
    grad_outputs = tuple(torch.randn_like(tensor) for tensor in (values, init_slot, init_mass))
    position_ids = torch.arange(T, device='cuda', dtype=torch.int32).expand(B, T).contiguous()
    decode_positions = torch.full((B, 1), T, device='cuda', dtype=torch.int32)
    # Detached one-token inputs select the fused autoregressive path.
    decode_inputs = tuple(tensor[:, :1].detach().contiguous() for tensor in inputs[:4])
    options = dict(embed_num=2, top_k=args.top_k, top_k_re_norm=0.5, impl_backend='cuda')

    print(f'GPU: {torch.cuda.get_device_name()}; dtype: {dtype}')
    print(f'B={B}, T={T}, H={H}, U={U}, P={P}, C={C}, top_k={args.top_k}, top_k_re_norm=0.5')
    print('Native extension: installed ramnet-ops; mass_aware=False and True.', flush=True)
    for mass_aware in (False, True):
        with torch.cuda.nvtx.range(f'mass_aware_{int(mass_aware)}'):
            with torch.cuda.nvtx.range('parallel_forward'):
                y, (slot, mass) = random_access_memory_attention(
                    w_addr, r_addr, values, gamma,
                    init_ram=(init_slot, init_mass), position_ids=position_ids,
                    mass_aware=mass_aware, **options,
                )
            with torch.cuda.nvtx.range('parallel_backward'):
                torch.autograd.grad((y, slot, mass), inputs, grad_outputs=grad_outputs)
            # Decode from the prefill state after backward has finished using it.
            with torch.no_grad(), torch.cuda.nvtx.range('autoregressive'):
                random_access_memory_attention(
                    *decode_inputs, init_ram=(slot.detach(), mass.detach()),
                    position_ids=decode_positions, mass_aware=mass_aware,
                    inplace=True, **options,
                )
    torch.cuda.synchronize()
    print('Profiling workload completed.')


if __name__ == '__main__':
    main()
