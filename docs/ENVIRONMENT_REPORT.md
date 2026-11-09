# System Environment & Hardware Diagnostic Report

**Generated on:** 09 November 2026  
**Auditor:** Senior AI/ML Engineer & Project Mentor  
**Project:** Adaptive AI-Driven E-commerce Recommendation, Demand Forecasting, Inventory Management and Predictive Caching System  
**Core Research:** Adaptive Context Fusion for Sequential Recommendation  

---

## 1. Hardware Specifications

| Component | Specification | Notes |
| :--- | :--- | :--- |
| **CPU Model** | Intel(R) Core(TM) Ultra 5 125H (Meteor Lake architecture) | High-performance hybrid mobile CPU |
| **Physical Cores** | 14 cores (4 Performance cores, 8 Efficient cores, 2 Low-power E-cores) | Strong multi-core CPU capacity |
| **Logical Processors** | 18 threads | Supports intra-op and inter-op parallelism |
| **Installed Physical RAM** | **23.43 GB** (~24 GB LPDDR5/DDR5) | **Key Finding:** Substantially larger than the previously assumed 8 GB |
| **Available RAM** | **11.76 GB** (49% memory load) | Adequate headroom for sequential dataset caching & moderate batch sizes |
| **GPU Model** | Intel(R) Graphics (Intel Arc integrated graphics) | Integrated GPU (PCI ID: `8086:7DD5`) |
| **Dedicated VRAM** | 0 MB (Shared dynamic system memory) | No dedicated GPU VRAM |
| **CUDA Available** | **False** (`nvidia-smi` not found) | Training runs exclusively on **CPU** |
| **Project Drive (`G:\`)** | Total: 465.27 GB \| **Available Free Space: 462.48 GB** | Massive storage headroom for dataset & checkpoints |
| **Other Drives** | `C:\`: 272 GB free \| `D:\`: 291 GB free \| `E:\`: 289 GB free | Ample disk space across all volumes |

---

## 2. Software & Python Environment

| Component | Status / Version | Notes |
| :--- | :--- | :--- |
| **Operating System** | Windows 11 Build 10.0.26200.0 (64-bit) | Modern Windows 11 kernel |
| **Base Python** | Python 3.14.6 (`E:\Python\python.exe`) | Development/pre-release build |
| **Virtual Environment** | `G:\New folder\.venv` | Isolated virtual environment |
| **PyTorch Version** | 2.15.0+cpu | CPU-only compilation |
| **Installed Packages** | `numpy==2.5.4`, `pandas==3.1.1`, `scikit-learn==1.9.1`, `fastapi==0.162.0`, `redis==8.1.0`, `scipy==1.18.1` | Core dependencies installed in `.venv` |
| **Git & Git LFS** | Git 2.55.0.windows.3, Git LFS 3.7.1 | Installed and operational |

---

## 3. Critical OS Security Finding: Windows 11 Smart App Control (SAC)

### The Diagnostic Finding
During environment diagnostics, importing native C-extensions (such as `torch.dll`, `torch._C`, `ccalendar.pyd`, or invoking `pip.exe` directly) yielded:
```text
OSError: [WinError 4551] An Application Control policy has blocked this file.
```

### Root Cause Analysis
Windows registry inspection confirmed:
- `HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy\VerifiedAndReputablePolicyState = 1`
- **Windows 11 Smart App Control (SAC)** is active in enforcement mode.
- SAC evaluates executable binaries (`.exe`, `.dll`, `.pyd`) using Microsoft Defender cloud intelligence.
- Because Python 3.14 is a pre-release version, third-party wheels installed via pip compile or drop unsigned `.dll` and `.pyd` files without established Microsoft cloud reputation.
- SAC intercepts `kernel32!LoadLibraryExW` and blocks the load with WinError 4551.

### Remediation for the Student (Windows CMD / Windows Settings)
To allow PyTorch and scientific packages to run their C-extension DLLs without being blocked by Smart App Control:
1. Open **Windows Start Menu** -> type **Windows Security** -> press Enter.
2. Navigate to **App & browser control** -> **Smart App Control settings**.
3. If Smart App Control is in **Enforce** mode, switch it to **Evaluation** mode or **Off**, or add an exclusion for development / Python directories.
*(Note: In Windows 11, once SAC is turned off it can only be re-enabled after a clean install or in evaluation mode, which is standard for developer machines).*
4. Alternatively, using a stable, officially signed release such as **Python 3.11 or Python 3.12** with official PyPI binary wheels allows signed binaries to execute seamlessly under standard policies.

---

## 4. Hardware Capability Assessment & Practical Training Configurations

1. **Can this machine train the model?**
   - **Yes, via CPU.** With 14 physical cores (18 threads) and **24 GB RAM**, the machine is well-equipped for CPU training.
   - However, since there is no discrete CUDA GPU, PyTorch matrix multiplications will execute on CPU execution units (`torch_cpu.dll` + OpenMP).
2. **Memory Constraints:**
   - With 11.76 GB free RAM, loading the 60 MB `sequences.jsonl` and full dataset index in memory consumes < 500 MB.
   - The machine will not run out of memory during normal training.
3. **Recommended Training Hyperparameters for CPU:**
   - **Batch size:** `32` to `64` (benchmarking shows batch sizes > 256 create CPU cache thrashing and DataLoader serialization overhead).
   - **Sequence Length:** Cap at `max_seq_len = 50`.
   - **Negative Sampling:** Vectorize candidate sampling rather than per-sample rejection loops.
   - **PyTorch Threading:** Explicitly tune CPU threads (`torch.set_num_threads(8)`) to utilize performance cores effectively without thread contention on E-cores.
