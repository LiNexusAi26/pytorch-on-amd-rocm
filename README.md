# PyTorch on AMD ROCm (MI300X)

Running standard PyTorch code on an **AMD Instinct™ MI300X** GPU (192 GB HBM3) in the AMD Developer Cloud, with **ROCm 7.2**. There are no code changes: on a ROCm build, PyTorch's `torch.cuda` / `"cuda"` device API dispatches to AMD's HIP runtime.

## What the notebook covers

1. **Verify the GPU and backend.** Checks `torch.cuda.is_available()` and the device name (`gfx942`). `torch.version.hip` is set and `torch.version.cuda` is `None`, which confirms a ROCm build.
2. **Tensors on the GPU.** Moves tensors to the GPU and tracks HBM allocation. Runs matrix multiplication through rocBLAS/hipBLASLt and times a 2048×2048 matmul on the GPU against the CPU.
3. **Training.** Builds a small `nn.Module` classifier and trains it with Adam + cross-entropy for 5 epochs. Loss goes from 2.31 to 2.11.
4. **Inference + `torch.compile`.** Loads Ultralytics **YOLO26n** onto the GPU and benchmarks batch-32 inference in eager mode and in each `torch.compile` mode.

## Results (MI300X, ROCm 7.2.53211, batch size 32)

| Mode | Latency | Throughput | vs. eager |
|---|---:|---:|---:|
| Eager | 12.67 ms | 2,526 img/s | — |
| `torch.compile` (default) | 10.96 ms | 2,920 img/s | +16% |
| `torch.compile` reduce-overhead | 10.92 ms | 2,929 img/s | +16% |
| `torch.compile` max-autotune | **9.17 ms** | **3,488 img/s** | **+38%** |

`max-autotune` spends extra compile time searching for faster Triton kernels for the MI300X. On this workload it gives the best throughput: 38% more images per second than eager.

## Run it

Open `PyTorch_on_AMD.ipynb` on any ROCm-supported AMD GPU with a ROCm build of PyTorch (for example on [AMD AI Notebooks](https://notebooks.amd.com)), then run all cells. The notebook installs `ultralytics` itself, and the YOLO weights download on first use.

## Takeaways

- `torch.cuda` is PyTorch's portable GPU API, not a vendor lock-in. Existing CUDA-style PyTorch code runs on AMD unchanged.
- `torch.version.hip` is the reliable way to tell which backend is actually running.
- `torch.compile` is a one-line change that gave a large inference speedup on AMD hardware.

## License

README and original additions: MIT © 2026 Khali Jenkins, LI Nexus AI. The notebook comes from AMD's "PyTorch on AMD" lab, run and benchmarked by Khali Jenkins; AMD's original lab content stays under AMD's terms.
