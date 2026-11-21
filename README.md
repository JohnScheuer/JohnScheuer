# João Felipe De Souza
### Senior AI Systems Engineer | LLM Inference Infrastructure, GPU/NPU Optimization & Heterogeneous Serving

[![LinkedIn](https://img.shields.io/badge/LinkedIn-joaofelipescheuer-0A66C2?style=flat-square&logo=linkedin)](https://linkedin.com/in/joaofelipescheuer)
[![Email](https://img.shields.io/badge/Email-johnfelipe13%40gmail.com-EA4335?style=flat-square&logo=gmail&logoColor=white)](mailto:johnfelipe13@gmail.com)
[![WhatsApp](https://img.shields.io/badge/WhatsApp-%2B55%2041%2099705--4864-25D366?style=flat-square&logo=whatsapp&logoColor=white)](https://wa.me/5541997054864)
![WeChat](https://img.shields.io/badge/WeChat-JohnScheuer7-07C160?style=flat-square&logo=wechat&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-JohnScheuer-181717?style=flat-square&logo=github&logoColor=white)

> Building production-grade LLM inference runtimes in C++/CUDA/PTX and
> Huawei CANN/Ascend C. Focused on heterogeneous PD disaggregation and
> H200-class serving infrastructure.

Focused on high-performance LLM inference, GPU/NPU kernel optimization, and heterogeneous distributed runtime design across NVIDIA CUDA and Huawei Ascend CANN ecosystems.

Based in Curitiba, Brazil (GMT-3). Open to remote (US/EU) and on-site (China) engagements. Z-Visa-ready for China relocation.

---

## Serving Runtime Stack

Production-oriented serving and inference runtime projects.

### custom-llm-serving-engine
**OpenAI-Compatible Serving Runtime**

- Continuous batching, SSE streaming, PagedAttention KV cache management.
- Prometheus metrics, graceful shutdown, health checks.
- 33/33 unit tests + 6/6 end-to-end scenarios passing.

### paged-attention-runtime
**PagedAttention + Scheduling Runtime (Single-GPU Study)**

- Custom CUDA implementation of block-based PagedAttention (logical to physical KV mapping).
- 2.89M tok/s kernel microbenchmark (small-head configuration, RTX 2070).
- 29x kernel optimization gain (v1 to v3): warp reduction + online softmax + shared memory tiling + half2 vectorization.
- 205-397x vs naive PyTorch attention (non-Flash baseline, attention-layer only).
- 66.7% memory reduction via block-based KV allocation.
- Includes continuous batching, swap-first preemption, and cost-based victim policy.

### distributed-inference-engine
**Distributed LLM Runtime**

- Multi-process runtime implementing Megatron-style Tensor Parallelism and Pipeline Parallelism.
- GPipe-style fill-drain micro-batching.
- KV cache sharding across processes.
- Bit-identical validation on Qwen2-0.5B weights (controlled setup).

### quantization-runtime
**Model Compression Research Implementation**

- From-scratch AWQ and GPTQ implementations.
- Validated on Qwen2-0.5B with 26.05 perplexity at 4-bit.
- Explores Hessian-based compensation vs activation-aware weighting.

---

## Flagship Infrastructure Projects

### hybrid-inference-runtime (2026)
**Heterogeneous PD Serving: NVIDIA Blackwell x Huawei Ascend 910B2**

- Disaggregated Prefill-Decode serving engine connecting NVIDIA RTX 5060 (Blackwell CC 12.0) and Huawei Ascend 910B2 (DaVinci V300 / CANN 8.6) across a live intercontinental WAN bridge.
- **32 empirical JSON artifacts and 39 high-resolution microarchitectural figures** from physical silicon characterization via the OpenI / Peng Cheng CloudBrain 3 research platform.
- Validated end-to-end between Curitiba (Brazil) and Peng Cheng CloudBrain 3 (China): TTFT 35.43 ms, TPOT 0.65 ms/token.
- Empirical characterization of the DaVinci V300 microarchitecture: Fractal-16 flat-latency law, L1 buffer spill at 1024 KB, 32 AI Core scaling at 3.23M tok/s, HBM2e stride collapse (-99.1% at s=256).
- Proved Ascend 910B2 achieves **83.5% silicon efficiency** (317.16 / 380 TFLOPS) — the ~60% gap vs NVIDIA H100 is fabrication node (SMIC 7nm DUV vs TSMC 4N EUV), not architecture.
- Advanced algorithm benchmarks: DeepSeek MLA (93% VRAM cut), DeepSeekMoE E=64/K=8 (2.85x), PagedAttention B=16 sweet spot, Zero-Copy CoW Forking (286x), FlashAttention Online Softmax (17 MB at 64k tokens), INT4 quantization (4.00x).
- High-level architecture and telemetry artifacts are open-source; production kernels are maintained separately for enterprise deployment.
- **Repository:** [github.com/JohnScheuer/hybrid-inference-runtime](https://github.com/JohnScheuer/hybrid-inference-runtime)

---

### cross-arch-kernel-porting (2026)
**LayerNorm Kernel: CUDA C++ vs Hand-Written PTX vs Ascend C**

- Implemented the same memory-bound LayerNorm kernel across three abstraction layers: CUDA C++ (SM-120), hand-written PTX (SM-120), and Ascend C (CANN 8.x).
- **Key finding:** Hand-written PTX with `ld.global.nc` was **4.3% slower** than `nvcc -O3` auto-vectorized code. Root cause: `.nc` bypasses L1 cache, which hurts multi-pass kernels (LayerNorm reads data 3 times). This demonstrates the importance of knowing *when not* to hand-tune.
- Demonstrated the architectural differences between NVIDIA's warp-synchronous model and Huawei's explicit triple-pipe (MTE/Vector/Cube) architecture.
- **Repository:** [github.com/JohnScheuer/cross-arch-kernel-porting](https://github.com/JohnScheuer/cross-arch-kernel-porting)

---
### paged-kv-cache-engine (2026)
**Virtual Memory Allocator & Fused PagedAttention CUDA Kernel**

- Implemented a production-grade virtual KV-cache memory manager in C++20/CUDA, inspired by OS paging and vLLM.
- **VRAM Fragmentation Elimination:** 49.23% memory savings (519.88 MB vs 1024.00 MB for 64 sequences) via 16-token block paging.
- **Copy-on-Write (CoW) Prefix Caching:** 100% LRU cache hit rate for shared system prompts, reducing VRAM usage from 250 MB to ~10 MB for 1024-token prefixes.
- **Fused PagedAttention v2:** 128-bit vectorized FP16 loads (`uint4`) and warp-level reduction (`__shfl_down_sync`), eliminating intermediate matrix materialization.
- **Performance Gains:** 3.06× TTFT speedup, 2.51× decode speedup, 2.85× throughput gain (8,840 tokens/sec).
- **Repository:** [github.com/JohnScheuer/paged-kv-cache-engine](https://github.com/JohnScheuer/paged-kv-cache-engine)

---

### dit-video-cache-accelerator (2026)
**Video DiT Feature Cache Accelerator (1.649x Speedup, INT8)**

- Implemented a spatio-temporal residual feature caching engine for multi-step Video Diffusion Transformers (Sora, Wan 2.1, Vidu), accelerating 50-step video denoising by **1.649× (39.37% time saved)**.
- **Fused 3D-RoPE + RMSNorm CUDA Kernel:** Eliminates intermediate global memory writes.
- **Layer-Asymmetric Drift Scheduler (AVX2):** Computes L1 drift and cosine similarity in SIMD, achieving a **65.67% cache hit rate**.
- **Dynamic INT8 Quantized Cache:** Reduces VRAM footprint from 906 MB to 453 MB with **0.9988 cosine similarity**.
- **Repository:** [github.com/JohnScheuer/dit-video-cache-accelerator](https://github.com/JohnScheuer/dit-video-cache-accelerator)

---

### disaggregated-kv-transport-engine (2026)
**Disaggregated Prefill-Decode KV-Cache Transport & FP8/INT8 Compression**

- Implemented a production-grade disaggregated KV-cache transport engine in C++20/CUDA, inspired by Mooncake, DistServe, and NVIDIA Dynamo.
- **Prefill-Decode Disaggregation:** Eliminates 25-50ms TPOT spikes by decoupling compute-bound Prefill from memory-bound Decode.
- **FP8/INT8 Compression:** 2.0× bandwidth savings (31.25 MB vs 62.50 MB) with 38.45 dB SQNR (cosine similarity 0.999995).
- **Sub-Millisecond Handoff:** P50 = 0.144 ms, P99 = 0.639 ms.
- **Repository:** [github.com/JohnScheuer/disaggregated-kv-transport-engine](https://github.com/JohnScheuer/disaggregated-kv-transport-engine)

---

### paged-kv-cache-engine (2026)
**Virtual Memory Allocator & Fused PagedAttention CUDA Kernel**

- Implemented a production-grade virtual KV-cache memory manager in C++20/CUDA, inspired by OS paging and vLLM.
- **VRAM Fragmentation Elimination:** 49.23% memory savings (519.88 MB vs 1024.00 MB for 64 sequences) via 16-token block paging.
- **Copy-on-Write (CoW) Prefix Caching:** 100% LRU cache hit rate for shared system prompts, reducing VRAM usage from 250 MB to ~10 MB for 1024-token prefixes.
- **Fused PagedAttention v2:** 128-bit vectorized FP16 loads (`uint4`) and warp-level reduction (`__shfl_down_sync`), eliminating intermediate matrix materialization.
- **Performance Gains:** 3.06× TTFT speedup, 2.51× decode speedup, 2.85× throughput gain (8,840 tokens/sec).
- **Repository:** [github.com/JohnScheuer/paged-kv-cache-engine](https://github.com/JohnScheuer/paged-kv-cache-engine)

---

#### wddm-paging-simulator (2026)
**Empirical Proof of WDDM Paging Collapse (up to 1013x)**

- Quantified the catastrophic throughput collapse when a GPU's physical VRAM is oversubscribed on Windows. Forced WDDM to page memory to system RAM (and eventually to the SSD) over PCIe Gen4.
- **Measured on RTX 5060 (8 GB):**
  - Run 1 (RAM available): **68.4× collapse** (P99: 3.01 ms → 169.49 ms, TFLOPS: 9.13 → 0.13).
  - Run 2 (RAM under pressure): **1013.1× collapse** (P99: 2.41 ms → 2797.32 ms, TFLOPS: 9.17 → 0.01).
- Proved that the penalty is not just the PCIe vs GDDR7 bandwidth ratio (14×). It depends on the entire OS memory hierarchy: when VRAM overflows and RAM is tight, the OS pages to the SSD, turning a memory-bound kernel into a disk-bound kernel.
- **Justifies strict physical-VRAM Admission Control in LLM runtimes** (vLLM, TGI) before OS-level paging destroys tail latency.
- **Repository:** [github.com/JohnScheuer/wddm-paging-simulator](https://github.com/JohnScheuer/wddm-paging-simulator)

---

### freetoken-throttle-benchmarks (2026)
**Edge-Native Inference & Statistical Cost Benchmarking**

- Benchmarked **FreeToken** (edge-native MoE engine from UC Berkeley/MIT) on consumer hardware (RTX 5060 8GB) using **Throttle** (statistical measurement tool).
- **Dense Baseline:** Achieved $0.81/M tokens (38% cost reduction via concurrency tuning).
- **MoE Stress Test:** Served a 21B-parameter MoE (`gpt-oss-20b`) on an 8GB GPU, rigorously measuring the **$19.17/M token cost** caused by CPU-GPU offloading bottlenecks.
- Validated that while consumer GPUs can serve dense models cost-effectively, frontier MoE models require ≥16GB VRAM for viable production economics.
- **Repository:** [github.com/JohnScheuer/freetoken-throttle-benchmarks](https://github.com/JohnScheuer/freetoken-throttle-benchmarks)

---

### mini-llm-inference-engine
**Full C++/CUDA Runtime**

- Transformer inference engine in pure C++/CUDA (no PyTorch execution path).
- 32.4k tok/s peak, achieving 87% of INT8 Tensor Core ceiling on RTX 2070.
- Custom Flash Attention, cuBLASLt INT8, CUDA Graphs, Megatron-style TP.
- Runs TinyStories 110M and TinyLlama 1.1B end-to-end.

---

### synthetic-exocortex-bci-gateway (2026)
**65,536-Channel Exocortex Gateway with Cognitive Entropy Offloading**

- Implemented a real-time BCI gateway in C++20/CUDA processing **65,536 neural channels at 1000 Hz**, decoding raw spikes into a 1024-dimensional semantic embedding space.
- **Cognitive Entropy (Shannon H(X)):** Dynamically triggers cloud GPU offloading when cognitive load exceeds a threshold (H > 42.5), enabling a true exocortex architecture.
- **Sub-Millisecond P50:** 971.49 µs for 65k channels (P99 = 2298 µs), with ISO 14708-3 bioheat safety (+0.09°C peak tissue rise).
- **AVX2 SIMD Demux:** 256-bit vectorized spike rate integration (8 channels per instruction) in ~786 µs.
- **Repository:** [github.com/JohnScheuer/synthetic-exocortex-bci-gateway](https://github.com/JohnScheuer/synthetic-exocortex-bci-gateway)

---

### neural-lace-hippocampal-memory-engine (2026)
**Sub-Millisecond Hippocampal Memory Encoding/Retrieval Coprocessor**

- Implemented a real-time hippocampal memory coprocessor in C++20/CUDA, bridging 2048 DG/CA3 input channels with a 4096-channel CA1 stimulation array.
- **Bio-Physical Rigor:** 2nd-order Volterra SIMD expansion (DG/CA3 pattern separation), Lisman-Jensen Theta-Gamma phase locking (LTP/LTD), and Mexican-hat spatial inhibition.
- **ISO 14708-3 Safety:** Pennes bioheat model with 100ms sliding window (max tissue rise 0.1586°C, 68% safety margin).
- **Sub-Millisecond Latency:** P50 = 119.96 µs, P99 = 520.92 µs (steady-state, excluding cold-start transient).
- **Repository:** [github.com/JohnScheuer/neural-lace-hippocampal-memory-engine](https://github.com/JohnScheuer/neural-lace-hippocampal-memory-engine)

---

### synthetic-spinal-cord-bridge (2026)
**Sub-500µs Closed-Loop Epidural Electrical Stimulation (EES) Engine**

- Implemented a clinically-grounded synthetic spinal cord bridge in C++20/CUDA, restoring motor function after spinal cord injury (SCI) by bridging motor cortex intent to 64-channel EES patterns.
- **ISO 14708-3 Compliance:** Hardware-enforced bio-safety sentinel (charge density limits, 1:1 biphasic balance, current headroom).
- **Sub-Millisecond Latency:** P50 = 51.21 µs, P99 = 172.27 µs (0.03% SLA violation rate).
- **Adaptive CPG:** Matsuoka-Kuramoto phase oscillator generating biologically plausible stance/swing gait dynamics.
- **Repository:** [github.com/JohnScheuer/synthetic-spinal-cord-bridge](https://github.com/JohnScheuer/synthetic-spinal-cord-bridge)

---

### realtime-bci-cxx-engine (2026)
**Sub-Millisecond C++20/CUDA Zero-Copy BCI Inference Engine**

- Implemented a production-grade C++20/CUDA BCI inference engine achieving **sub-millisecond closed-loop latency** (P99 = 183.91 µs) on a 128-channel motor cortical array at 1000 Hz.
- **Zero-Copy Architecture:** Uses `cudaHostAllocMapped` to eliminate PCIe memcpy overhead.
- **Lock-Free SPSC Ring Buffer:** Cache-line aligned (`alignas(64)`) with C++20 atomics to eliminate false sharing.
- **AVX2 SIMD:** Common Average Reference (CAR) filtering in 44 ns (256-bit registers).
- **SLA Compliance:** 0.0000% violation rate, leaving 940 µs of headroom for complex kinematics.
- **Repository:** [github.com/JohnScheuer/realtime-bci-cxx-engine](https://github.com/JohnScheuer/realtime-bci-cxx-engine)

---
### closed-loop-neurostim-engine (2026)
**Sub-500µs Bidirectional Closed-Loop Neurostimulation Engine (C++20/CUDA)**

- Implemented a bidirectional closed-loop neurostimulation feedback engine in C++20/CUDA, achieving **sub-500µs end-to-end latency** (P99 = 312.45 µs) across 10,000 feedback cycles.
- **Bio-Physical Safety:** 1:1 charge-balanced biphasic pulse encoding (Q+ = Q-) to prevent tissue damage.
- **Hybrid Pipeline:** AVX2 SIMD transient suppression (~40 ns) + CUDA Zero-Copy mapped memory (~23 µs) + CUDA biphasic encoder (~38 µs).
- **SLA Compliance:** 99.60% of cycles under the 500 µs hard real-time bound.
- **Repository:** [github.com/JohnScheuer/closed-loop-neurostim-engine](https://github.com/JohnScheuer/closed-loop-neurostim-engine)

---

### triton-snn-fused-kernels (2026)
**High-Performance Spiking Neural Network GPU Runtime (Triton)**

- Implemented a suite of fused OpenAI Triton kernels for SNNs, Spiking Transformers, and on-chip plasticity.
- **Fused LIF Neuron:** 1.20× speedup over PyTorch eager mode at 10M elements.
- **Fused 2D STDP Plasticity:** 6.23× speedup at 4.19M synapses.
- **Fused Causal Spiking Attention:** 7.32× speedup at sequence length T=2048.
- Eliminated redundant VRAM round-trips by fusing ODE integration, spike thresholding, surrogate gradients, and causal attention into single SRAM-resident thread blocks.
- **Repository:** [github.com/JohnScheuer/triton-snn-fused-kernels](https://github.com/JohnScheuer/triton-snn-fused-kernels)

---
### cybernetic-retinal-prosthetic-engine (2026)
**Sub-500µs Cybernetic Retinal Prosthetic Engine (1024 Channels)**

- Implemented a real-time synthetic vision-to-neural stimulation bridge in C++20/CUDA for next-generation retinal prosthetics (1000 FPS / 1000 Hz).
- **Bio-Physical Rigor:** Dual parallel ON/OFF retinal pathways (512+512 channels) with Difference-of-Gaussians (DoG) receptive fields.
- **ISO 14708-3 Safety:** Sub-dermal thermal sentinel (max temp rise 0.12°C, 76% safety margin) and photonic density caps.
- **Kiroshi Saccadic Controller:** Dampens stimulation during high-velocity eye movements (>300°/s) to prevent cortical flash overload.
- **Sub-Millisecond Latency:** P50 = 120.57 µs, P99 = 421.48 µs (0.63% SLA violation rate).
- **Repository:** [github.com/JohnScheuer/cybernetic-retinal-prosthetic-engine](https://github.com/JohnScheuer/cybernetic-retinal-prosthetic-engine)

---

### cortical-column-sim (2026)
**Real-Time Cortical Column Simulation (10,000 Neurons / 10M Synapses)**

- Implemented an event-driven cortical column simulator in CUDA-accelerated PyTorch, replicating biological neocortical microcircuits (Izhikevich 2003, Dale's Law).
- **Achieved 0.68x Real-Time Factor (1.46 ms per 1.0ms biological step)** with 8.71× speedup over dense outer-product STDP baselines.
- **O(1) flat memory scaling** (1.16 GB constant), while BPTT hits OOM (14.7 GB) at T=5,000 steps.
- Demonstrated the foundation for sub-millisecond neuroprosthetics, closed-loop BCIs, and whole-brain emulation.
- **Repository:** [github.com/JohnScheuer/cortical-column-sim](https://github.com/JohnScheuer/cortical-column-sim)

---
### bci-neuromorphic-sim (2026)
**Real-Time Brain-Computer Interface with Neuromorphic Decoding**

- Implemented a closed-loop BCI simulator bridging Izhikevich (2003) biological neuron dynamics with a hardware-accelerated R-STDP decoder.
- **Achieved 1.18 ms per-trial latency** (sub-millisecond) vs. 12.80 ms for a BPTT LSTM baseline, staying below the 10ms biological closed-loop limit.
- **Memory footprint is O(1)** (100.5 MB at T=1000ms), while the BPTT baseline scales to 683.9 MB (6.8× reduction). 
- Decoded 4 motor intentions (Up/Down/Left/Right) from a 128-channel cortical spike array with 90.2% accuracy.
- **Repository:** [github.com/JohnScheuer/bci-neuromorphic-sim](https://github.com/JohnScheuer/bci-neuromorphic-sim)

---
### neuromorphic-snn-sim (2026)
**Spiking Neural Network vs Dense MLP: The Sparsity Paradox**

- Implemented a Leaky Integrate-and-Fire (LIF) SNN from scratch in PyTorch and compared it against a dense MLP on a motor control task.
- **Measured 98.34% sparsity** (only ~17 of 1000 neurons fire per timestep), but the SNN was **276× slower on GPU** due to sequential timesteps and sparse operation inefficiency.
- **Key insight:** 98% sparsity only translates to 1.2× fewer FLOPs on a GPU because the hardware charges for empty timesteps. The full **122× energy advantage** only materializes on event-driven neuromorphic silicon (Loihi 2, SpiNNaker 2).
- Demonstrated that algorithm (SNN), hardware (neuromorphic), and workload (sparse/temporal) must co-design for real-world advantage.
- **Repository:** [github.com/JohnScheuer/neuromorphic-snn-sim](https://github.com/JohnScheuer/neuromorphic-snn-sim)

---
### stdp-learning-on-loihi-sim (2026)
**Reward-Modulated STDP for Neuromorphic Inference (O(1) Memory)**

- Implemented Reward-Modulated Spike-Timing-Dependent Plasticity (R-STDP) in PyTorch, training a Spiking Neural Network to **96.4% accuracy on binary MNIST** without backpropagation.
- **Memory footprint is O(1)** regardless of simulation length. At T=10,000, BPTT uses 596 MB while R-STDP uses 68.8 MB (8.66× reduction), preventing OOM crashes.
- Demonstrated **continual learning** with zero catastrophic forgetting (frozen weights, mean |ΔW| = 0.000000) when expanding from 2 to 4 classes.
- **Repository:** [github.com/JohnScheuer/stdp-learning-on-loihi-sim](https://github.com/JohnScheuer/stdp-learning-on-loihi-sim)

---
### snn-surrogate-gradients (2026)
**Spiking Neural Network Training with Surrogate Gradients**

- Implemented a Leaky Integrate-and-Fire (LIF) SNN from scratch in PyTorch using Backpropagation Through Time (BPTT) and surrogate gradients (straight-through estimator).
- **Achieved 95.0% accuracy on MNIST with only T=10 timesteps**, maintaining 78% sparsity.
- Quantified the accuracy-sparsity-energy-latency design space: demonstrated that accuracy saturates at T≈10, and that the **43.9× energy advantage** on neuromorphic hardware (Loihi 2) decreases with more timesteps (down to 2.4× at T=200).
- Implemented a custom Pareto front analysis (V_th vs. accuracy vs. sparsity) to identify the optimal deployment region.
- **Repository:** [github.com/JohnScheuer/snn-surrogate-gradients](https://github.com/JohnScheuer/snn-surrogate-gradients)

---

### sm75-tensorcore-microkernel
**PTX-Level GEMM Engineering**

- Manual PTX instruction emission for Tensor Core GEMM.
- Outperforms cuBLAS on specific 2048x2048x2048 configuration (SM75 tuned).
- Achieves 60-65% of cuBLAS performance at 8192^3.
- Auto-tuning over WARPS / STAGE_K / ILP_DEPTH configuration space.

---

### fused-int4-gemm-sm75
**INT4 CUDA Kernel + LLM Integration**

- Bit-accurate INT4 weight-only quantization kernel using raw PTX assembly.
- 1.000 cosine similarity vs FP16 baseline (layer-level validation).
- End-to-end Qwen2-0.5B integration: -14.7% VRAM usage with coherent outputs.
- Documents SM75 structural limits (no cp.async, no native INT4 MMA operands).

---

### llm-fusion-compiler
**Compiler MVP with CUDA Codegen**

- Full pipeline: IR to CUDA codegen to nvcc to GPU execution.
- 9 Transformer fusion patterns (GEMM+Bias+GeLU, LayerNorm fusion, etc.).
- 10.5 TFLOPS peak on RTX 2070 (37% of SM75 theoretical peak).
- Templated CUDA generation with type/shape specialization.

---
### realtime-bilingual-voice-engine (2026)
**Offline Real-Time Speech Translation with CUDA Whisper & AVX2 VAD**

- Implemented a 100% offline real-time bilingual voice engine in C++20/CUDA, designed for live technical interviews and streaming translation (English ↔ Mandarin/Portuguese).
- **Ultra-Low Latency Hot-Path:** AVX2 SIMD VAD (P99 = 7.53 µs) and lock-free SPSC ring buffer (>125M samples/sec).
- **Async CUDA Whisper FP16:** 1.5-second sliding window with local agreement text stabilization (<300 ms SLA) to prevent word-flickering.
- **Zero-Dependency Audio:** WASAPI Loopback (Windows) / PulseAudio (Linux) for capturing system audio from Zoom, Meet, or WeChat.
- **Repository:** [github.com/JohnScheuer/realtime-bilingual-voice-engine](https://github.com/JohnScheuer/realtime-bilingual-voice-engine)

---

## Selected R&D Systems

- **flash-attention-sm75-register-fused** — Register-fused FlashAttention (5.0 TFLOPS peak, roofline-validated).
- **flash-attention-sm75** — FlashAttention v1 forward pass in CUDA (SM75).
- **fused-backward-kernels-sm75** — Fused GEMM+Bias+GeLU backward kernels (3.1x vs autograd at M=1024).
- **speculative-decoding-runtime** — 1.41x speedup via draft-model verification.
- **npu-performance-model** — Cycle-approximate DaVinci V300 microarchitectural emulator (Ascend 910B2).
- **vllm-multinode-diagnostics** — Multi-node telemetry harness with coordinated-omission-safe latency reporting.

---

## Technical Stack

| Layer | Technologies |
|-------|-------------|
| GPU & Low-Level (NVIDIA) | CUDA C++, PTX, Tensor Cores (WMMA), CUDA Graphs, Nsight Compute |
| NPU & Low-Level (Huawei) | Ascend C (C++ VLIW), CANN 8.6, DaVinci V300 (Cube/Vector/MTE), HCCL, torch_npu |
| Compilers | IR design, CUDA codegen, MLIR/LLVM concepts, Ascend Tiling Engine |
| AI Frameworks | PyTorch, PyTorch-NPU, HuggingFace, PEFT, ONNX, vLLM, SGLang |
| Distributed | NCCL, HCCL, torch.distributed, Tensor Parallelism, Pipeline Parallelism, PD Disaggregation |
| Serving | FastAPI, Continuous Batching, PagedAttention, KV Management, Chunked Prefill |
| Backend | Redis, PostgreSQL, Prometheus |
| DevOps | Docker, GitHub Actions |
| Orchestration | Kubernetes (multi-tenant GPU clusters, custom operators in Go, NVIDIA Device Plugin, MIG, Volcano, Kueue, Ray on K8s) |
| Languages | C, C++17/20, CUDA, PTX, Python, Rust |

---

## Selected Quantitative Results


### H200 Validation (2026)
**Paged-KV-Cache Engine Benchmarked on NVIDIA H200 NVL (SM90)**

- **Throughput:** 26,348.5 tok/s (3× faster than local RTX 5060).
- **TTFT:** 2.536 ms.
- **TPOT:** 2.429 ms/step (P99 = 2.442 ms).
- **VRAM Savings:** 49.23% (proven with 100% LRU prefix cache hit rate).
- **Numerical Fidelity:** Max absolute error 0.00083 (vs. CPU FP64), below the 1e-3 threshold.
- **3/3 Diagnostic Tests Passed:** Allocator, ref-count, OOM safety, Copy-on-Write, and PagedAttention correctness.
- **Build Note:** Compiled with `CMAKE_CUDA_ARCHITECTURES=90` for native SM90 Tensor Core codegen.


### H200 vLLM FP8 Validation (2026)
**512-Request Stress Test on NVIDIA H200 NVL (FP8, Prefix Caching, Chunked Prefill)**

- **Total Throughput:** 67,486.24 tok/s (input + output).
- **Output Throughput:** 4,499.08 tok/s (peak: 14,720 tok/s).
- **Requests:** 512/512 completed, 0 failures.
- **KV Cache Capacity:** 4.33M tokens (132× capacity for 32k-token requests).
- **Prefix Cache Hit Rate:** 43.1%.
- **TTFT Median:** 2,554 ms (P99: 10,200 ms).
- **TPOT Median:** 43.99 ms (P99: 54.68 ms).
- **Limitation:** The Qwen2.5-7B checkpoint lacks calibrated FP8 scales for attention. vLLM used scale 1.0, so this validates performance, not accuracy. A BF16 vs FP8 equivalence test is required before production.

### H200 Hardware Characterization (2026)
**Benchmarked on NVIDIA H200 NVL (SM90, 139.8 GB HBM3e)**

- **Pure VRAM Bandwidth:** 4094.60 GB/s (HBM3e).
- **BF16 Tensor Core Peak:** 701.02 TFLOPS.
- **Hardware Ridge Point:** 171.21 FLOP/Byte. Any kernel below this threshold (e.g., Decode, PagedAttention, LayerNorm) is **memory-bound**.
- **Prefill vs Decode:** TTFT scales linearly with prompt length (12.3 ms at 128 tokens to 118.9 ms at 4096 tokens), while TPOT remains constant at ~31 ms. **Proved that LLM Decode is strictly memory-bandwidth-bound.**
- **Batch Scaling:** Throughput scales linearly (26.9 tok/s at batch 1 to 1028.8 tok/s at batch 32) while per-user TPOT stays flat (~31 ms), validating the need for Continuous Batching.

### H200 vLLM vs HuggingFace Baseline (2026)
**Benchmarked on NVIDIA H200 NVL (139.8 GB HBM3e), Qwen2.5-7B-Instruct BF16**

- **HuggingFace (Naive):** 449.50 tok/s (4.56 s for 32 prompts × 64 tokens).
- **vLLM (PagedAttention + Continuous Batching):** 5,731.74 tok/s (0.36 s for the same workload).
- **Speedup:** **12.75×** throughput gain. Proves that PagedAttention (zero fragmentation) and Continuous Batching are mandatory for production LLM serving.

### H200 Roofline Analysis (2026)
**Empirical Proof that LLM Decode is Memory-Bound**

- **Measured Bandwidth:** 4095.50 GB/s (HBM3e).
- **Hardware Ridge Point (BF16):** 171.17 FLOP/Byte.
- **Prefill (T=2048):** 61.55 ms, 506.83 TFLOPS (72.3% of BF16 peak). Arithmetic Intensity: 2048 FLOP/Byte (compute-bound).
- **Decode (T=1, B=1):** 8.84 ms, 1.72 TFLOPS. Arithmetic Intensity: 1.0 FLOP/Byte (memory-bound).
- **Decode Floor:** 3.72 ms (weights / bandwidth). Effective bandwidth: 1722.9 GB/s (42.1% of peak).
- **Conclusion:** Decode is 294.1× lower compute utilization than Prefill. Optimizations must target memory bandwidth (PagedAttention, KV Cache compression, PD Disaggregation), not FLOPs.


| Achievement | Project / Platform |
|-------------|---------|
| 1013× throughput collapse (WDDM paging to SSD) | RTX 5060 (wddm-paging-simulator) |
| 83.5% silicon efficiency (317 / 380 TFLOPS) | Ascend 910B2 physical characterization |
| 1189.25 GB/s HBM2e saturation | Ascend 910B2 memory subsystem |
| 1378.62 GB/s HBM2e write peak | Ascend 910B2 R/W asymmetry |
| 3.23M tok/s (32 AI Core saturation) | Ascend 910B2 multi-core scaling |
| 0.65 ms/token TPOT (intercontinental) | hybrid-inference-runtime |
| 286x Zero-Copy CoW Forking speedup | Ascend 910B2 PagedAttention |
| 93% VRAM reduction (DeepSeek MLA) | Ascend 910B2 serving algorithms |
| 314.18 GB/s GDDR7 saturation | NVIDIA RTX 5060 Blackwell |
| 32.4k tok/s peak | mini-llm-inference-engine |
| 87% INT8 Tensor Core ceiling | mini-llm-inference-engine |
| 2.89M tok/s kernel microbenchmark | paged-attention-runtime |
| 29x kernel optimization gain | paged-attention-runtime |
| 10.5 TFLOPS compiler-generated | llm-fusion-compiler |
| 1.41x speedup speculative decoding | speculative-decoding-runtime |
| 26.05 PPL at 4-bit (AWQ) | quantization-runtime |

---

## Experience

**AI Infrastructure Engineer (Contract)** — Confidential Leading Chinese LLM Company (Under NDA) | Sep 2025 – Mar 2026

- Engineered production LLM inference infrastructure with Rust/Tokio async pipelines and backpressure-safe concurrency.
- Worked across driver ↔ runtime ↔ framework boundaries to debug cross-layer performance issues (memory, latency, throughput).
- Collaborated with distributed teams on GPU memory profiling and long-context KV cache allocation.

**Software Architecture Lead** — ZBrasil | Apr 2025 – Aug 2025

- Led backend architecture for high-concurrency, cross-border data processing systems in C++/Python.
- Reduced redundant compute overhead by ~25% via batch coalescing, kernel fusion, and memory restructuring.
- Coordinated distributed teams across UTC-3 / UTC+8 timezones.

---

## Open Source

Contributed to LLM Inference Handbook (llm-inference-at-scale) — module on observability signal coverage for LLM serving.

---

## Contact

**LinkedIn:** [linkedin.com/in/joaofelipescheuer](https://linkedin.com/in/joaofelipescheuer)
**Email:** johnfelipe13@gmail.com
**WeChat:** JohnScheuer7
**Location:** Curitiba, Brazil — Open to remote (US/EU) and on-site (China)
