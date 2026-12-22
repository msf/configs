# Strix Halo (gfx1151)

Ryzen AI Max+ 395, 40 CUs, LPDDR5X-8000 on a 256-bit bus: 256 GB/s peak, 228 GB/s measured streaming read (Loom 1 GiB read kernel on a DevLab runner, with and without the active wait); 59 TFLOP/s dense f16 spec, never sustained: random-data WMMA holds 43.8 TFLOP/s at the 85 W BIOS balanced limit (DevLab runners; the roofline default) and 48.4 at 123 W (BIOS performance), see prefill.md.
GPU memory is system RAM (`memory_bytes: null` here: there is no device pool to clamp to). DevLab runners:
`[strix-halo, devlab-dispatch, Linux, self-hosted]` - always include `Linux`, or a job can land on a Windows runner. The card's
default preset (`<first>`) is tuned here; no fit table (every package fits).
Serving: `--pool_backing=fixed` (`card.serve_args`, no `--memory_bytes`), as on the R9700: hrx-loom 0.2.0's elastic backing costs Strix 5-8 % steady prefill
and a 3-request ramp; fixed backing commits the preset's `context_capacity` KV and the weights eagerly. `--memory_bytes` stays the elastic option (several models share one budget).
Stock hosts: `--parameter_mode=preload` (`card.preload_max_weight_bytes` = 40 GB of weights, decimal) avoids ROCm/hrx-system#3332 (the default parameter mode fails under the stock 8 MiB memlock on Linux 7.0); the preloaded host copy shares the 128 GB with GPU memory (35B-A3B passed, the 122B OOMs), so a package above the limit keeps the default mode and its Quick start says to start loom-serve with `systemd-run --user ... -p SystemCallFilter=~io_uring_setup` (or raise `ulimit -l`). `card_lib.card_serve_args` / `package_serve_args` decide, the card and `devlab_perf.sh serve_alone` use the same function.

Windows (DevLab Windows runners: 128 GB, 512 MB BIOS VGM carve-out that cannot be changed; re-measure when hrx-loom's Windows backend changes):
- GPU-visible allocations fail (libamdf 0x9) at about 84-90 GiB committed, at every context: a package with ~80 GiB of weights
  (Qwen3.8-Flash-Next) loads its weights and then cannot allocate KV, and elastic backing fails earlier. It needs a machine with a
  larger carve-out; do not re-sweep presets for it on these runners.
- Decode runs 0.61-0.91x Linux across the dense and MoE cards measured (indicative ranges, one profiling campaign). Shares of Windows decode time: the completion spin is a no-op (WDDM exposes only KERNEL queues; a fix
  polls the progress fence) 4-20 %; UCLK drops while CPU and GPU idle (4 busy threads restore it) 0-9 %; ~30 us more per submit+wait
  through the KMD 4-7 %; memory-bound kernels slower even at max GFX/UCLK/SOCCLK (FCLK suspected, unreadable without a ring-0 tool) up
  to 10 %. Clocks are readable through ADL PMLog (`atiadlxx.dll` via ctypes). These fixes belong to hrx-system: describe them there.
- Record background CPU during a Windows run and discard the run above 5 % (stray processes on a runner skew it); compare Windows
  numbers only within one job.

Data: `device.json` (card entry, roofline preset, runner, DevLab device block).
