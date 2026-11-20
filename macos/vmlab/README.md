# vmlab: Linux kernel/storage test VMs on an Apple Silicon Mac

Two boxes, split by what each backend can do (measured 2026-11-12, M5 Max, macOS 26):

| Box | Backend | Use for | Memory |
|---|---|---|---|
| `dev` | OrbStack machine, Debian 13 arm64 (`orb-dev-setup.sh`, then `linux/setup-home.sh --shell-only`); `shlinux` | interactive Linux shell with git (forwarded SSH agent), builds (native + amd64 cross), userspace tests, io_uring | freed memory returns to macOS within ~90 s |
| `golden-<tag>`, `t-*`, `lab` | Lima VZ VMs (`vmlab`) | anything needing its own kernel: KVM guests, ZFS, ublk, loop, LVM/dm-thin, kernel A/B | held until the VM stops |

OrbStack machines share OrbStack's kernel (7.2.x): no `/dev/kvm` (nested KVM is
unsupported), no out-of-tree modules (no ZFS), no dm-thin, and isolated machines
get no ublk/loop/dm devices. Lima VZ has nested KVM and boots any kernel, but
Virtualization.framework never returns touched guest memory (no free-page
reporting), so keep Lima VMs short-lived and stop `lab` when idle.

`dev` is isolated (`orb create --isolated --forward-ssh-agent --mount <dir>:<guest-dir>`):
no `/mnt/mac`, no Mac commands, but the Mac's SSH agent is forwarded, so any process
in it can use your keys while it runs. Don't run untrusted code there.

## Build on dev without leaving scratch

The checkout and toolchains persist. Build outputs and test scratch belong to one foreground job. From the project directory on the Mac:

```sh
V="$HOME/.agents/skills/linux-vm/scripts/linux-vm"
"$V" run sh -ec 'cargo build; cargo test'  # one target tree for both commands
"$V" clean                               # recover idle jobs after an interruption
"$V" setup-cleanup                       # existing machine: install the recovery timer
```

`run` creates an empty Btrfs subvolume per invocation on `dev`, not a snapshot of the checkout. It sets `CARGO_TARGET_DIR`, `GOCACHE`, `GOTMPDIR` and `TMPDIR`; point other outputs, including test disk images, at `$BUILD_WORKSPACE`. Copy results you need out before returning. Direct `orb` commands, hard-coded temp paths and detached daemons are outside this contract. The synced checkout is **not** rolled back.

On exit the runner removes the workspace. After a crash, the next run or `clean` reaps idle workspaces; a held job lease protects active ones. `setup` includes the optional systemd recovery timer: five minutes after boot and every six hours thereafter. Check it with `orb -m dev systemctl list-timers 'linux-vm-clean@*'`. The timer never resets the whole machine. No baseline snapshot needs to be maintained for an empty build directory.

### Legacy Cargo caches

From this directory on the Mac, run `./devclean` to list Cargo caches directly
under `dev:~/target`, largest first. `./devclean remove NAME` previews one cache;
append `--apply` to delete it. Finish any jobs using its binaries first. Project
checkouts, `/var/tmp` test results, and Lima disks are outside its scope.

OrbStack normally returns unused blocks automatically. If Mac free space lags,
`./devclean trim` requests discard on the guest root filesystem. Compare the
reported host free space and allocated size (`du`) of the shared OrbStack image,
not its nominal file length. Never remove or truncate the image itself.

## Pi on dev

With Pi and Node/npm on the guest PATH, stop guest Pi sessions and run on the Mac:

```sh
bash ~/configs/macos/sync-pi-config.sh --orb
bash ~/configs/macos/sync-pi-auth.sh --orb
```

Both commands default to OrbStack machine `dev`; pass another name after `--orb`
to select it. Config sync deploys the Mac's manifest-selected main profile and
reinstalls extension dependencies and Pi packages on Linux. It preserves an
existing guest local-model URL; fresh loopback URLs use `host.orb.internal`.

Auth sync replaces `~/.pi/agent/{auth,mcp-auth}.json` with private, atomic copies.
It does not copy browser profiles, environment secrets or keychain entries.
Restart guest Pi afterwards. Repeat auth sync after re-authenticating on the Mac;
OAuth refresh-token rotation can invalidate the other copy.

For Lima, use `--lima [instance]`. The original `[instance]` invocation still
works and defaults to `linux-dev`; that old instance has been deleted.

## Golden image

`deb13-golden.yaml` + `provision.sh`: Debian 13 arm64, ZFS from trixie-backports
(DKMS), nested KVM with GICv3 sysreg trapping (without it nested guests stall
randomly), build-essential, fio, bpftrace, perf, lvm2, btrfs, xfs, no container
runtime, no host mounts, no forwarded ports or SSH agent.

```sh
vmlab golden <tag> [--param KERNEL=...] [--param KFLAVOR=cloud-arm64]   # ~3.5 min
vmlab golden <tag> --refresh        # reinstall guest/ tools, rerun selftest, restamp (~10 s)
```

`KERNEL` is `stock` (trixie), `backports` (newest trixie-backports), or
`snapshot/<YYYYMMDDTHHMMSSZ>/<abi>` for an exact kernel from snapshot.debian.org,
e.g. `snapshot/20260317T000000Z/6.18.15+deb13`. Build one golden per kernel for
A/B kernel tests. The build reboots into the selected kernel, purges every other
kernel, runs `guest/vmlab-selftest` (kernel, vgic trap, KVM, ZFS zvol + ext4,
ublk, io_uring, LVM thin + xfs, btrfs subvolumes) and writes `/etc/vmlab-golden`
(also `~/.cache/vmlab/golden-<tag>.txt`). Lima reruns provisioning on every boot;
a stamp makes reruns and clones no-ops.

## Disposable test VMs

For a single test, use `vmlab once --input ./fixture -- ./test.sh`. Write requested results to `/lab/out`; the host keeps the output directory while `once` removes its clone, staged inputs, and newly allocated disk, including after a failed test. `ab` scopes both clones the same way unless you request `--keep`. A host crash can interrupt teardown. Inspect VM and disk inventory rather than assuming export means cleanup.

Use `new` only when you need to keep a VM across commands. Its caller owns `rm`. To hand off a retained volume, mark the VM with `keep`, stop it, and record both names. `gc` previews expired, stopped, recorded clones without a keep marker; `--yes` applies. It never grants permission to delete an unrecorded or detached disk.

```sh
vmlab new <task> [--from TAG] [--disk 64GiB|0] [--cpus 8] [--memory 8] [--raw-disk]
vmlab put <task> <mac paths>...      # -> /lab/in (read-only in the guest)
vmlab run <task> [--timeout 30m] script.sh [args]   # root; log + /lab/out on the Mac
vmlab shell <task>
vmlab ab <task> script.sh <inputs-a> <inputs-b> [--keep]   # two fresh clones, diff of out/
vmlab rm <task> ; vmlab keep <task> ; vmlab gc [--hours 24] [--yes] ; vmlab ls
```

Host files live in `~/.cache/vmlab/vms/t-<task>/{in,out}`; `rm` keeps `out/`.
Measured: `new` 10 s (APFS clone of the golden disk costs 32 KB; includes a 64 GiB
sparse data disk with the lab layout), `run` overhead ~3 s, `rm` <1 s.
`tests/nested-heartbeat.sh` boots a cloud-hypervisor guest that heartbeats under
disk load; 40/40 with the vgic trap, stalls without it.

## Storage inside a VM: labctl

The data disk becomes VG `lab`: thin pool `lab/thin` (45%), zpool `lab` on
`lab/zfs` (25%), btrfs `lab/scratch` with zstd at `/lab/scratch` (25%).
Everything is created per task and removed with one command:

```sh
sudo labctl zvol <task> <name> 4G          # sparse, volblocksize=16K, compression=off
sudo labctl lv   <task> <name> 8G          # thin LV
sudo labctl fs   <task> <name> 8G xfs|ext4|btrfs   # mounted at /lab/mnt/<task>/<name>
sudo labctl subvol <task> ; sudo labctl snap <task> <new-task>
sudo labctl drop <task> ; sudo labctl ls
```

## lab: the persistent hand-experiment VM

```sh
vmlab lab create [--from TAG] [--size 250GiB]   # clone + persistent disk "lab-data"
vmlab lab shell ; vmlab lab stop
vmlab lab recreate [--from TAG]   # fresh OS from a newer golden; lab-data is kept
```

`vmlab-lab-up.service` re-activates the VG, imports zpool `lab` and mounts
`/lab/scratch` on every boot, including after `recreate`.

## Gotchas found while building this

- `dmesg | grep -q` under `pipefail` fails: grep exits early and dmesg dies of SIGPIPE.
- macOS PATH may resolve GNU `cp`, which has no `-c` (APFS clone): use `/bin/cp -c`.
- `limactl delete -f` kills the VM; uncommitted btrfs writes are lost. Stop first.
- Debian's cloud-arm64 `vmlinuz` is a raw arm64 `Image`, usable directly by cloud-hypervisor.
- Debian 13 has glibc 2.41: binaries built on newer distros may need static linking.
- OrbStack `--mount` has no read-only option; `orb-dev-setup.sh` remounts the share
  read-only at boot (prevents accidents, not a security boundary).
