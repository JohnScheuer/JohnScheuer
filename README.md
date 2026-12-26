# João Felipe de Souza · 若昂索萨

### Staff ML Systems & AI Compiler Engineer
**HPC · LLM Inference · Heterogeneous Accelerators · Robotics & Control**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-joaofelipescheuer-0A66C2?style=flat-square&logo=linkedin)](https://linkedin.com/in/joaofelipescheuer)
[![Email](https://img.shields.io/badge/Email-Contact-EA4335?style=flat-square&logo=gmail&logoColor=white)](mailto:johnfelipe13@gmail.com)
![WeChat](https://img.shields.io/badge/WeChat-JohnScheuer7-07C160?style=flat-square&logo=wechat&logoColor=white)

I work at the intersection of AI systems, compiler engineering and heterogeneous computing, with 8+ years of software engineering experience. My focus is the engineering that connects model architecture to efficient execution: GPU/NPU kernels, memory systems, distributed inference, runtime scheduling, compiler IR and hardware-aware optimization.

My research also extends to robotics, embodied AI, scientific computing and control systems.

**Current location:** Curitiba, Brazil · **Planned relocation:** China, 2027  
**Open to:** Staff/Senior engineering, technical leadership and R&D opportunities in China and internationally.

中国方向：AI 系统、异构计算、推理基础设施、编译器优化、高性能计算与机器人控制。计划于 2027 年赴中国发展。欢迎通过微信联系。

---

## Core engineering domains

| Domain | Focus |
|---|---|
| AI compilers | LLVM/MLIR, IR design, operator fusion, CUDA code generation, hardware-aware lowering |
| GPU/NPU systems | NVIDIA CUDA/PTX, Blackwell SM120, Huawei Ascend C/CANN, ROCm, accelerator profiling |
| LLM inference | Prefill/decode disaggregation, PagedAttention, KV-cache allocation, prefix caching, quantization |
| Distributed runtimes | Tensor and pipeline parallelism, scheduling, memory admission, NCCL/HCCL, observability |
| Robotics & scientific computing | Native C++ simulation, kinematics, dynamics, motion planning, feedback control |

## Featured research platform — KINETRA 金特拉

[![KINETRA](https://raw.githubusercontent.com/JohnScheuer/kinetra/main/assets/brand/kinetra-hero-vector.svg)](https://github.com/JohnScheuer/kinetra)

**Robotics & Control Research Platform — Precision through control**

[C++20 · MuJoCo · Eigen · v1.0.0](https://github.com/JohnScheuer/kinetra/releases/tag/v1.0.0)

- Native seven-DOF manipulator modeling, kinematics and rigid-body dynamics.
- Cartesian impedance, hybrid force/position control and adaptive contact control.
- RRT-Connect motion planning, safety supervision, fixed-step simulation and telemetry.
- Interactive Three.js Control Center, replay visualization and experiment artifacts.
- Historical validation: 46/46 Release and 46/46 Debug ASan/UBSan cases; 64 PASS, 8 DEGRADED and 0 FAIL within the scoped 72-outcome multiseed campaign.

The v1.0.0 distribution is a simulation-based research release, closed with qualifications. It does not establish physical robot validation, certified safety or hard-real-time guarantees. See the repository for evidence, exceptions and reproducibility notes.

[**Explore KINETRA**](https://github.com/JohnScheuer/kinetra) · [**Showcase V3**](https://github.com/JohnScheuer/kinetra#kinetra-showcase-v3) · [**简体中文**](https://github.com/JohnScheuer/kinetra/blob/main/README.zh-CN.md)

[![KINETRA Showcase V3](https://raw.githubusercontent.com/JohnScheuer/kinetra/main/assets/brand/kinetra-showcase-v3.jpg)](https://github.com/JohnScheuer/kinetra#kinetra-showcase-v3)

---

## Flagship AI infrastructure

| Project | Research focus |
|---|---|
| [hybrid-inference-runtime](https://github.com/JohnScheuer/hybrid-inference-runtime) | Heterogeneous NVIDIA Blackwell × Huawei Ascend prefill/decode serving and accelerator characterization |
| [paged-kv-cache-engine](https://github.com/JohnScheuer/paged-kv-cache-engine) | C++/CUDA block allocator, copy-on-write prefix caching and fused PagedAttention |
| [disaggregated-kv-transport-engine](https://github.com/JohnScheuer/disaggregated-kv-transport-engine) | KV transport, prefill/decode handoff and FP8/INT8 compression |
| [cross-arch-kernel-porting](https://github.com/JohnScheuer/cross-arch-kernel-porting) | LayerNorm across CUDA C++, hand-written PTX and Ascend C |
| [llm-fusion-compiler](https://github.com/JohnScheuer/llm-fusion-compiler) | Compiler MVP: IR, fusion patterns, specialized CUDA generation and GPU execution |
| [mini-llm-inference-engine](https://github.com/JohnScheuer/mini-llm-inference-engine) | Native C++/CUDA transformer inference runtime |
| [custom-llm-serving-engine](https://github.com/JohnScheuer/custom-llm-serving-engine) | OpenAI-compatible serving, continuous batching, streaming and metrics |
| [distributed-inference-engine](https://github.com/JohnScheuer/distributed-inference-engine) | Multi-process tensor/pipeline parallelism and KV-cache sharding |

## Selected experimental results

These are previously reported measurements from individual research workloads. Kernel throughput, model throughput, microbenchmarks and end-to-end serving are distinct quantities. They should not be compared without matching workload, hardware, baseline and measurement scope.

| Study | Selected reported observation |
|---|---|
| NVIDIA H200 NVL characterization | ~4.095 TB/s measured memory bandwidth; roofline analysis of prefill and decode |
| H200 Qwen2.5-7B BF16 serving | 12.75× throughput versus the tested naive Hugging Face workload |
| H200 vLLM FP8 stress test | 512/512 requests completed; 4,499 output tokens/s; accuracy equivalence not established |
| Paged KV-cache engine | 49.23% memory savings in the reported 64-sequence experiment |
| Cross-architecture LayerNorm | Hand-written PTX variant 4.3% slower than the tested nvcc-optimized baseline |
| WDDM memory pressure | Up to 1,013× throughput collapse in the reported RTX 5060 oversubscription workload |

See individual repositories for experimental scope and limitations. These results do not constitute general production guarantees or cross-platform performance claims.

<details>
<summary><strong>More inference, GPU kernels and systems research</strong></summary>

| Project | Focus |
|---|---|
| [paged-attention-runtime](https://github.com/JohnScheuer/paged-attention-runtime) | Block-based attention and single-GPU scheduling |
| [quantization-runtime](https://github.com/JohnScheuer/quantization-runtime) | AWQ and GPTQ research implementations |
| [sm75-tensorcore-microkernel](https://github.com/JohnScheuer/sm75-tensorcore-microkernel) | PTX-level Tensor Core GEMM and tuning |
| [fused-int4-gemm-sm75](https://github.com/JohnScheuer/fused-int4-gemm-sm75) | INT4 weight-only quantization and LLM integration |
| [dit-video-cache-accelerator](https://github.com/JohnScheuer/dit-video-cache-accelerator) | Video diffusion feature caching and compression |
| [wddm-paging-simulator](https://github.com/JohnScheuer/wddm-paging-simulator) | GPU memory oversubscription and tail-latency characterization |

Additional research includes register-fused attention, fused backward kernels, speculative decoding, NPU performance modeling and distributed inference diagnostics.

</details>

<details>
<summary><strong>Neuromorphic computing & synthetic neural-system research</strong></summary>

These repositories explore simulation and software architectures, not clinical devices, demonstrated restoration of biological function or medical certification.

- [triton-snn-fused-kernels](https://github.com/JohnScheuer/triton-snn-fused-kernels)
- [cortical-column-sim](https://github.com/JohnScheuer/cortical-column-sim)
- [bci-neuromorphic-sim](https://github.com/JohnScheuer/bci-neuromorphic-sim)
- [neuromorphic-snn-sim](https://github.com/JohnScheuer/neuromorphic-snn-sim)
- [stdp-learning-on-loihi-sim](https://github.com/JohnScheuer/stdp-learning-on-loihi-sim)
- [snn-surrogate-gradients](https://github.com/JohnScheuer/snn-surrogate-gradients)
- [synthetic-exocortex-bci-gateway](https://github.com/JohnScheuer/synthetic-exocortex-bci-gateway)
- [neural-lace-hippocampal-memory-engine](https://github.com/JohnScheuer/neural-lace-hippocampal-memory-engine)
- [synthetic-spinal-cord-bridge](https://github.com/JohnScheuer/synthetic-spinal-cord-bridge)
- [realtime-bci-cxx-engine](https://github.com/JohnScheuer/realtime-bci-cxx-engine)
- [closed-loop-neurostim-engine](https://github.com/JohnScheuer/closed-loop-neurostim-engine)
- [cybernetic-retinal-prosthetic-engine](https://github.com/JohnScheuer/cybernetic-retinal-prosthetic-engine)

</details>

<details>
<summary><strong>Other applied systems</strong></summary>

- [realtime-bilingual-voice-engine](https://github.com/JohnScheuer/realtime-bilingual-voice-engine) — Local speech processing with CUDA Whisper, SIMD VAD and streaming architecture.

</details>

[**Browse all public repositories**](https://github.com/JohnScheuer?tab=repositories)

---

## Technical stack

| Layer | Technologies |
|---|---|
| Languages & systems | C, C++17/20, Python, Rust, Linux |
| NVIDIA | CUDA, PTX, WMMA, cuBLASLt, CUDA Graphs, Nsight Compute |
| Huawei | Ascend C, CANN, DaVinci, HCCL, torch_npu |
| Compiler & AI | LLVM/MLIR, PyTorch, Triton, ONNX, Hugging Face |
| Distributed serving | vLLM, SGLang, NCCL, tensor/pipeline parallelism |
| Simulation & control | MuJoCo, Eigen, Three.js |
| Infrastructure | Docker, Kubernetes, Prometheus, GitHub Actions |

## Engineering practice

- Hardware-aware optimization guided by profiling and measurable bottlenecks.
- Explicit separation of numerical correctness, kernel performance and end-to-end throughput.
- Reproducible experiments, regression tests, documented failure cases and evidence provenance.
- Technical leadership across runtime, compiler and accelerator boundaries.

## Professional background

- **AI Infrastructure Engineer (contract)** — Confidential Chinese LLM company; inference infrastructure, asynchronous pipelines, accelerator profiling and KV-cache systems.
- **Software Architecture Lead** — ZBrasil; high-concurrency backend architecture and coordination across distributed teams.
- **Open-source contribution:** LLM Inference Handbook, observability signal coverage for LLM serving.

## Contact

- **LinkedIn:** [linkedin.com/in/joaofelipescheuer](https://linkedin.com/in/joaofelipescheuer)
- **Email:** [johnfelipe13@gmail.com](mailto:johnfelipe13@gmail.com)
- **WeChat:** `JohnScheuer7`
- **WhatsApp:** [Contact](https://wa.me/5541997054864)
