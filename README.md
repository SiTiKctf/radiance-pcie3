# radiance-pcie3

**A fork of [Radiance](https://codeberg.org/StillDeadcode/radiance) v2.12.0 tuned to run mixture-of-experts models larger than VRAM on one 16 GB Radeon behind a PCIe 3.0 link.**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![GPU: gfx1200](https://img.shields.io/badge/GPU-gfx1200-red.svg)
![ROCm: 7.2.4](https://img.shields.io/badge/ROCm-7.2.4-orange.svg)

Radiance is an inference server for AMD GPUs, written in C++20 and HIP, with OpenAI- and Anthropic-compatible APIs. When a model's experts do not fit in VRAM, it keeps the hot ones on the card and reads the rest from host memory. On PCIe 3.0 that link is the bottleneck, so this fork moves fewer bytes across it, moves them at better times, and sizes the GPU kernels for a 16-WGP card.

On Qwen4-35B-A3B with a 197k-token context, decode went from **101.0 to 140.1 tok/s** (IQ3R) and from **55.2 to 79.4 tok/s** (IQ4R).

- [Test hardware](#test-hardware)
- [Results](#results)
- [What changed](#what-changed)
- [Build](#build)
- [Run](#run)
- [Environment variables](#environment-variables)
- [Quality checks](#quality-checks)
- [Limits](#limits)
- [Upstream and license](#upstream-and-license)

## Test hardware

| Part | Used for every measurement below |
|---|---|
| GPU | AMD Radeon RX 9060 XT 16 GB (`gfx1200`, 16 WGPs), 16 GB Resizable BAR |
| CPU | Intel Xeon E5-2670 v3 (Haswell-EP, 12 cores / 24 threads, AVX2) |
| RAM | 32 GB DDR4-2133, dual channel, about 28.5 GB/s (STREAM) |
| Link | PCIe 3.0 x16, about 12.5 GB/s host to device and 13.2 GB/s device to host |
| Storage | NVMe SSD (WD SN520) |
| Software | Debian 13, ROCm 7.2.4 |

## Results

All figures are tokens per second on Qwen4-35B-A3B, from one machine. The configurations compared are:

| Name | Meaning |
|---|---|
| **Base** | The starting point, before any work in this fork |
| **Tuned** | IQ3R only: the base with tuned settings |
| **Stocklike** | IQ4R only: this fork's native `gfx1200` build, configured like stock |
| **Stage 3** | This fork with the settings under [Run](#run) |

### IQ3R: the fastest option

![IQ3R decode throughput for Base, Tuned and Stage 3](docs/charts/iq3r_benchmarks.svg)

| Benchmark | Base | Tuned | Stage 3 | Stage 3 vs. Base |
|---|---:|---:|---:|---:|
| `bench512`, cold run | n/a | 93.5 | **170.5** | n/a |
| `bench512`, warm run | 136.2 | 132.1 | **179.6** | +32% |
| `32k` decode | 117.8 | 101.6 | **119.8** | +2% |
| `197k` decode, 600 tokens | 101.0 | n/a | **140.1** | +39% |
| `197k-71` decode, 71 tokens | 56.2 | 95.3 | **147.3** ¹ | 2.6x |
| `32k` prefill | n/a | **4,762** | 3,747 | n/a |

| Latency | Base | Tuned | This fork |
|---|---:|---:|---:|
| `197k-71`, time to first token | n/a | 0.824 s | **0.200 s** ¹ |
| Second turn (72 new tokens), time to first token | 1.611 s | 0.261 s | **0.154 s** |

¹ Measured on an earlier build of this fork (Phase 2, run R6), the last one run with that script.

With 8,192-token prefill passes, `32k` measured 3,797 tok/s prefill and 131.0 tok/s decode.

### IQ4R: higher-precision weights

![IQ4R decode throughput for Base, Stocklike and Stage 3](docs/charts/iq4r_benchmarks.svg)

| Benchmark | Base | Stocklike | Stage 3 | Stage 3 vs. Base |
|---|---:|---:|---:|---:|
| `bench512`, cold run | 64.8 | 111.4 | **136.9** | 2.1x |
| `bench512`, warm run | 102.2 | 121.9 | **150.3** | +47% |
| `32k` decode | 83.9 | 91.4 | **109.9** | +31% |
| `197k` decode, 600 tokens | 55.2 | 61.4 | **79.4** | +44% |
| `197k-71` decode, 71 tokens | 60.7 | n/a | **99.95** ² | +65% |
| `32k` prefill | **4,364** | 2,913 | 3,633 | -17% |

² Measured on an earlier build of this fork (Phase 2, run R5).

The Stage 3 runs draft 3 tokens a step. Drafting 7 raised `32k` decode to 146.8 tok/s and warm `bench512` to 153.1 tok/s; 3 is the setting used at 197k.

### PCIe traffic

![PCIe traffic before and after](docs/charts/pcie_traffic.svg)

| Traffic | Before | Stage 3 | Change |
|---|---:|---:|---:|
| IQ3R, device to host | 6.74 GiB (Base) | **0.00 GiB** | -100% |
| IQ4R, device to host | 12.38 GiB (Stocklike) | **0.02 GiB** | -99.8% |
| IQ4R, host to device | 567.1 GiB (Stocklike) | **330.7 GiB** | -41.7% |

On IQ4R, the number of expert reads that overflowed the prefill staging ring fell from 15,091 to 0.

## What changed

- **VRAM comes back to the experts sooner.** Memory lent to a long prefill returns at the first decode step after it, instead of two seconds later.
- **Hot experts stay on the card.** When lent VRAM is recalled, hot experts swap places with cold ones on the card instead of being dropped and read again.
- **Demotions stop crossing the link.** With `copyless-residents`, an expert that keeps a host copy is dropped rather than written back. This now also works when host memory can hold only some of the copies; the coldest residents get them.
- **Refills are paced.** Refilling empty expert slots is spread over several steps, so the copies do not hold up compute.
- **The staging ring can be resized.** At 704 MiB, IQ4R prefill no longer overflows it.
- **The expert prefetch can be turned off.** It cost more than it saved on this link, and turning it off frees its VRAM.
- **Kernels are sized for 16 WGPs.** Launch thresholds tuned on a 32-WGP card are halved on smaller cards.
- **The n-gram row cache can be larger.** A 512 MiB limit gives a 274 MiB cache here and cut SSD reads by 10.9%.
- **Expert placement can be learned.** The server can save which experts real traffic used and place them at the next start.

The changes are in `core/engine*.cpp`, `core/place/`, `core/runtime/xprefetch.cpp`, `libavx/avx_ngram.cpp` and `libr4d/`, with tests in `tests/place_test.cpp`. To see them all, run `git diff v2.12.0 -- core libavx libr4d tests`.

## Build

You need Linux, git, CMake 3.21 or later, Ninja, and ROCm 7.2.4 in `/opt/rocm` (set `ROCM_PATH` if it is elsewhere). Turn on **Above 4G Decoding** and **Resizable BAR** in the firmware.

```sh
git clone https://github.com/SiTiKctf/radiance-pcie3.git
cd radiance-pcie3
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS=gfx1200
cmake --build build -j"$(nproc)"
ctest --test-dir build -L '^fast$' --output-on-failure
```

To build and test the CPU backend on a machine without ROCm, run `./build.sh --no-hip`.

A native ROCm 7.2.4 build also mattered for memory: on the test machine it made AMDGPU virtual memory management available where the stock image did not, which let 1.1 to 1.6 GiB more VRAM move between the KV cache and the experts.

## Run

You need a Qwen4-35B-A3B `.rad` container. [`docs/QWEN4-35B.md`](docs/QWEN4-35B.md) covers conversion and links to published ones. Set the `model` path in the example for your quantization:

- [`configs/pcie3/qwen4_35b_iq3r_rx9060xt.yaml`](configs/pcie3/qwen4_35b_iq3r_rx9060xt.yaml)
- [`configs/pcie3/qwen4_35b_iq4r_rx9060xt.yaml`](configs/pcie3/qwen4_35b_iq4r_rx9060xt.yaml)

The examples carry the measured memory, prefill, KV cache and drafting settings. The paths, context limit, port and single-sequence limit are example values to adapt.

**IQ3R**

```sh
export RADIANCE_HOME="$PWD/build/radiance_home"
RADIANCE_XP_DISABLE=1 RADIANCE_PLE_CACHE_MB=512 \
build/bin/radiance --config configs/pcie3/qwen4_35b_iq3r_rx9060xt.yaml
```

**IQ4R**

```sh
export RADIANCE_HOME="$PWD/build/radiance_home"
RADIANCE_XP_DISABLE=1 RADIANCE_PLE_CACHE_MB=512 RADIANCE_STAGE_RING_MB=704 \
build/bin/radiance --config configs/pcie3/qwen4_35b_iq4r_rx9060xt.yaml
```

The other optimizations are on by default. Add `--check` to validate a file without serving it.

### Expert profile

The Stage 3 results used a saved expert profile. On `bench512`, it added 14.5 tok/s to the cold run. To make one:

1. Start the server with `RADIANCE_EXPERT_PROFILE_SAVE=/var/lib/radiance/profiles/iq3r.profile.json`.
2. Send it your usual kind of traffic, then stop it cleanly. The file is written on exit.
3. Uncomment `expert-profile` in the configuration and restart without the variable.

## Environment variables

These are the variables this fork adds. Each is read once, at startup or first use.

### Expert placement and VRAM

| Variable | Default | Effect |
|---|---|---|
| `RADIANCE_ARENA_HOLD_MS` | `-1` | How long VRAM lent to a large step is held afterwards, in ms. `-1` releases it at the first decode step once the prompt is finished; `2000` restores upstream behavior |
| `RADIANCE_HEAT_RECLAIM` | `1` | On a recall, swaps hot experts with cold ones inside VRAM. Needs `copyless-residents`. `0` turns it off |
| `RADIANCE_PARTIAL_COPYLESS` | `1` | When host memory cannot hold a copy of every resident expert, gives copies to the coldest first. `0` starts from the hottest |
| `RADIANCE_FAST_REFILL` | `1` | Paces the refill of empty expert slots. `0` fills them all at once, as upstream does |
| `RADIANCE_REFILL_MOVES` | `256` | Most slots of one size class refilled per step (64 to 1024) |
| `RADIANCE_STAGE_RING_MB` | `0` (automatic) | Size of the prefill staging ring in MiB (128 to 768). The room comes from the expert or KV budget, not the VRAM headroom |
| `RADIANCE_EXPERT_PROFILE_SAVE` | unset | File that receives the expert usage counts at a clean stop, for `expert-profile` |

### Prefetch and caching

| Variable | Default | Effect |
|---|---|---|
| `RADIANCE_XP_DISABLE` | `0` | `1` turns the expert prefetch off and frees its VRAM |
| `RADIANCE_XP_BEHIND` | `3` | How many lists the prefetch may fall behind before it drops a request (1 to 8) |
| `RADIANCE_XP_MIN_USE` | `0.30` | Share of prefetched copies that must be used for the prefetch to keep running (0.05 to 0.95) |
| `RADIANCE_PLE_CACHE_MB` | `0` (upstream size) | Upper limit for one n-gram row cache in MiB (64 to 2048) |

### Speculative decoding

These apply to the DFlash2 drafter with `draft-depth: adaptive`.

| Variable | Default | Effect |
|---|---|---|
| `RADIANCE_DF2_PCIE_AUTO` | `0` | `1` picks the draft depth from the live share of experts read over the link: deeper when few are, close to 3 when many are |
| `RADIANCE_DF2_RHO` | `0` (off) | Fixed cost of a step, in verified rows. Above 0, depth is chosen by expected tokens per unit of cost instead of `draft-depth-stop` |
| `RADIANCE_DF2_GAMMA` | `0` | How fast the cost of a row grows with depth. Used with `RADIANCE_DF2_RHO` |

### GPU kernels

| Variable | Default | Effect |
|---|---|---|
| `RADIANCE_GFX1200_TUNE` | `1` | Uses launch thresholds scaled for cards of 16 WGPs or fewer. `0` uses the 32-WGP values, which you need when unlike cards must agree to the bit |
| `RADIANCE_CLIFF_WAVES` | `0` (by card) | Overrides the wave count whose multiples launches avoid (64 to 1048576) |
| `RADIANCE_GROUP_M` | `0` (by card) | Overrides the row grouping used to size GEMM launches (1 to 1024) |
| `RADIANCE_IQR_SPLIT_WAVES` | `0` (by card) | Overrides the wave target for splitting IQR GEMMs (1 to 65536) |
| `RADIANCE_MOE_ONE_WAVE_MIN` | `0` (by card) | Overrides the row count from which expert GEMMs use one wave per tile (1 to 128) |
| `RADIANCE_COLD_NT` | `0` | Experimental. `1` reads host-resident experts with non-temporal loads. **Leave it off:** see below |

`RADIANCE_COLD_NT=1` with `RADIANCE_MOE_ONE_WAVE_MIN=20` sped up 197k prefill slightly but slowed decode: `bench512` fell from 150 to 109 tok/s and `32k` from 110 to 83 tok/s.

## Quality checks

The long-context settings store the KV cache in rotated 4-bit (`i4r`). It was compared with 8-bit (`i8`) over 3,111 positions of English, French, Python and C++:

| Check | Result |
|---|---:|
| Same top-1 token as `i8` | 99.10% |
| Mean KL divergence from `i8` | 0.00544 |
| Median KL divergence from `i8` | 0.000034 |
| Strict JSON tool calls | 10/10 |
| Needle recall, at each of 512, 32k and 197k tokens | 3/3 |

The first three rows measure the KV cache format only. They do not compare the quantized weights with the original model.

## Limits

- Everything was measured on one machine with one model family. Expect different numbers elsewhere, and possibly different best settings.
- Prefill is slower at `32k` than the best earlier result: 3,747 against 4,762 tok/s on IQ3R, and 3,633 against 4,364 tok/s on IQ4R. The Stage 3 settings favor decode.
- The gain on IQ3R at `32k` is small: 2% over Base.
- The smaller-card kernel thresholds change the order of some floating-point sums, so output can differ from upstream in the last bits.

## Upstream and license

This is an unofficial fork of **Radiance v2.12.0**, by Deadcode and the Radiance contributors. The engine, the server, the kernels and the model support are their work. Please report problems with this fork here, not upstream.

- Upstream source: [codeberg.org/StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)
- Upstream README, with supported models, Docker and conversion: [`README.upstream.md`](README.upstream.md)
- Configuration and API guide: [`docs/GUIDE.md`](docs/GUIDE.md)

Licensed under [Apache-2.0](LICENSE), like the original. Keep [`NOTICE`](NOTICE) with any copy or derivative. Model weights have their own licenses.
