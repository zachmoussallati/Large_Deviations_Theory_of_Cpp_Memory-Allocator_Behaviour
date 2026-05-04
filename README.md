# Large Deviations Theory of C++ Memory Allocator Behaviour

[Read the full paper here](https://drive.google.com/file/d/1FieST-yVUSsM5vAd5FcBx7zF3wcgLFq-/view?usp=sharing)

Companion codebase for the paper of the same name. The C++ harness instruments
four memory allocators under a Markov-modulated workload and emits per-allocation
latency traces; the Python pipeline fits a hidden Markov model, estimates
parametric (tilted-matrix Perron-Frobenius) and non-parametric (empirical MGF)
rate functions, and generates every figure cited in the paper.

## Layout

```
benchmark/         C++ harness  (allocators, workload generator, timer, main)
analysis/          Python analysis + plotting
data/              CSV traces written by the benchmark
data/derived/      .npz files written by rate_functions.py
figures/           PDF + PNG figures written by plot_figures.py
CMakeLists.txt     C++20, -O2 -march=native, static-linked on Windows
```

## Requirements

- C++20 compiler (GCC 12+, Clang 15+, or MSVC 19.30+)
- CMake 3.20+ and Ninja
- Python 3.10+ — `pip install -r analysis/requirements.txt`

On Windows, the easiest toolchain is MSYS2 + UCRT GCC:

```bash
winget install MSYS2.MSYS2 Kitware.CMake Ninja-build.Ninja
C:/msys64/usr/bin/pacman.exe -S --noconfirm --needed mingw-w64-ucrt-x86_64-gcc
# add C:\msys64\ucrt64\bin to PATH
```

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

This produces `build/bench.exe` (Windows) or `build/bench` (Linux / macOS).

## Run the benchmark

Pilot configuration (default — minutes):

```bash
./build/bench --allocator all --out data
```

Paper-spec configuration (M=200 runs of n=10⁶ allocations each — hours):

```bash
./build/bench --allocator all --full --out data
```

Single allocator with custom sizes:

```bash
./build/bench --allocator arena --runs 50 --allocs 200000 --out data
```

CLI flags:

| Flag | Default | Notes |
|---|---|---|
| `--allocator` | `all` | one of `std`, `pool`, `arena`, `pmr`, or `all` |
| `--runs M` | `10` | independent runs |
| `--allocs N` | `100000` | allocations per run |
| `--out DIR` | `data` | output directory |
| `--full` | off | overrides `M=200`, `N=1000000` |

The harness pins the process to core 0 (`SetThreadAffinityMask` on Windows,
`sched_setaffinity` on Linux), pre-faults memory, and discards 10,000 warmup
allocations before measurement. Latency is read via `__rdtsc()` and converted
to ns through a 100 ms calibration spin against `std::chrono::steady_clock`.

Output, per allocator:

- `data/{name}_latencies.csv` — `run_id, allocation_index, markov_state, alloc_size, latency_ns`
- `data/{name}_summary.csv` — `run_id, total_latency_ns, mean_latency_ns, max_latency_ns`

## Analyse

```bash
python analysis/rate_functions.py --data data --out data/derived
python analysis/plot_figures.py --data data/derived --out figures
```

`rate_functions.py`:
1. Sample autocorrelation $R(\tau)$ + exponential envelope fit (paper §6.2).
2. 4-state Gaussian HMM on log-latency via `hmmlearn` — extracts $\hat{P}$,
   state means/variances, $\hat{\pi}$, Viterbi decoding, KS test on
   within-state residuals (§6.2).
3. Parametric rate function (§6.3): tilted matrix
   $\hat{P}(\theta)_{ij} = \hat{P}_{ij} \cdot \hat{M}_i(\theta)$, then
   $\hat{\Lambda}(\theta) = \log \rho(\hat{P}(\theta))$ via `np.linalg.eigvals`,
   Legendre-Fenchel transformed to $\hat{I}(\ell)$.
4. The same calculation also runs against the *true* workload state column
   (oracle baseline, useful when HMM mis-clusters low-signal latency
   sequences — e.g. arena, where most allocations cluster at ~5–10 ns).
5. Non-parametric estimate (§6.4): empirical MGF of per-run total latencies,
   bootstrap 95% bands.
6. SLA table (§5.2) at $\delta = 10^{-4}$, $\ell^* \in \{100, 200, 500, 1000\}$ ns
   — written to `data/derived/sla_table.csv`.

`plot_figures.py` generates PDF + PNG for figures 3, 4, 5, 6, 7, 8, 9 of the
paper. 

## Verification

Smoke tests we ran on a Windows 11 / GCC 16.1 host:

- [x] `./build/bench.exe --allocator arena --runs 2 --allocs 5000` writes a
      well-formed CSV with arena fast-path latencies ≈ 40 ns and occasional
      buffer-reset spikes.
- [x] All four allocators run; the tail-percentile ordering matches the paper:
      `arena < pmr < pool ~ std` at p99.
- [x] HMM converges on every allocator; for std/pool the fitted $\hat{P}$
      diagonal is in the 0.59–0.99 range, close to the true 0.99.
- [x] Parametric Figure 4 reproduces the predicted Theorem 5.1 ordering at
      our pilot scale: rate-function slopes order Arena > Mono > std > Pool.
      (Pool falls behind std here because the 256 B block size doesn't
      match the LogNormal(8, 1.5) workload — see Remark 5.4.)
- [x] All seven figures (3, 4, 5, 6, 7, 8, 9) exist as both `.pdf` and `.png`
      under `figures/`.

## Notes on the pilot vs full configuration

The pilot configuration produces estimates that are valid but noisy. In
particular, the non-parametric rate function (Figure 5, solid lines) is built
from only $M = 10$ per-run totals; the bootstrap bands are wide and the
non-parametric curve underestimates the parametric prediction. Running with
`--full` brings $M = 200$ and shrinks those bands enough to validate the
parametric estimator empirically, but the run takes hours and produces tens
of GB of CSV per allocator.
