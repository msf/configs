#!/usr/bin/env python3
"""Run a foreground build with fresh outputs, or collect abandoned workspaces."""
import contextlib
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path.home() / '.cache/linux-vm/workspaces-v1'
MARK = '.linux-vm-lease-v1'


@contextlib.contextmanager
def directory_fd(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        yield fd
    finally:
        os.close(fd)


def check_root():
    if ROOT.resolve() != ROOT or os.getuid() == 0:
        raise ValueError('requires a local, unredirected user workspace')
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    stat = ROOT.stat()
    if stat.st_uid != os.getuid() or stat.st_mode & 0o077:
        raise ValueError(f'not a private workspace root: {ROOT}')
    fs = subprocess.check_output(['stat', '-f', '-c', '%T', ROOT], text=True).strip()
    if fs not in {'btrfs', 'ext2/ext3', 'xfs', 'tmpfs'}:
        raise ValueError(f'refusing workspace on {fs}')
    return fs


def remove_idle(job):
    """Caller holds the namespace lock. Never follow job aliases or mountpoints."""
    if job.is_symlink() or not job.is_dir() or not (job / MARK).is_file():
        return
    with directory_fd(job) as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        for line in Path('/proc/self/mountinfo').read_text().splitlines():
            mount = re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), line.split()[4])
            if Path(mount) == job or job in Path(mount).parents:
                raise ValueError(f'refusing mounted workspace: {job}')
        # On OrbStack subvolume delete ioctl is privileged, but rmdir on the
        # empty user-owned subvolume succeeds. rmtree unlinks symlinks as links.
        work = job / 'build'
        if work.exists():
            shutil.rmtree(work)
        (job / MARK).unlink()
        job.rmdir()


def reap():
    with directory_fd(ROOT) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for job in ROOT.glob('job-*'):
            remove_idle(job)


def run(cmd, fs):
    with directory_fd(ROOT) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        job = Path(tempfile.mkdtemp(prefix='job-', dir=ROOT))
        (job / MARK).touch()
        try:
            with directory_fd(job) as lease:
                fcntl.flock(lease, fcntl.LOCK_EX)
                fcntl.flock(lock, fcntl.LOCK_UN)
                return build(cmd, job / 'build', fs, lease)
        finally:
            # Close our fd rather than LOCK_UN: a surviving child retains the lease.
            fcntl.flock(lock, fcntl.LOCK_EX)
            remove_idle(job)


def build(cmd, work, fs, lease):
    if fs == 'btrfs' and shutil.which('btrfs'):
        subprocess.run(['btrfs', 'subvolume', 'create', work], stdout=subprocess.DEVNULL, check=True)
    else:
        work.mkdir()
    target, tmp = work / 'target', work / 'tmp'
    target.mkdir()
    tmp.mkdir()
    env = dict(os.environ, BUILD_WORKSPACE=str(work), CARGO_TARGET_DIR=str(target),
               GOCACHE=str(work / 'go-cache'), GOTMPDIR=str(tmp),
               TMPDIR=str(tmp), TMP=str(tmp), TEMP=str(tmp))
    result = subprocess.run(cmd, env=env, pass_fds=[lease])
    return result.returncode if result.returncode >= 0 else 128 - result.returncode


def main():
    args = sys.argv[1:]
    if args != ['clean'] and not (len(args) > 1 and args[0] == 'run'):
        sys.exit('usage: build-workspace.py clean | run COMMAND [ARG ...]')
    fs = check_root()
    reap()
    return run(args[1:], fs) if args[0] == 'run' else 0


if __name__ == '__main__':
    sys.exit(main())
