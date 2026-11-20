#!/usr/bin/env bash
# Run as an ordinary Linux user. Optional arg: path to the guest runner.
set -euo pipefail
runner=$(realpath "${1:-$(dirname "$0")/../orb/build-workspace.py}")
d=$(mktemp -d "$HOME/.linux-vm-test.XXXXXXXX")
trap 'rm -rf -- "$d"' EXIT
export HOME=$d
w() { python3 "$runner" "$@"; }
root=$HOME/.cache/linux-vm/workspaces-v1
# shellcheck disable=SC2016 # expand inside the build
w run sh -ec 'test -d "$CARGO_TARGET_DIR"; test "$GOCACHE" = "$BUILD_WORKSPACE/go-cache"; touch "$TMPDIR/probe"; echo "$BUILD_WORKSPACE" > "$HOME/first"; test "$1" = "two words"' _ 'two words'
[[ ! -e $(cat "$HOME/first") ]]
# Check the Go tool's effective paths and compile without network dependencies.
export GOMODCACHE="$HOME/retained-modules"
printf 'package main\nfunc main() {}\n' > "$HOME/probe.go"
# shellcheck disable=SC2016 # expand inside the build
w run sh -ec '
    test "$(go env GOCACHE)" = "$BUILD_WORKSPACE/go-cache"
    test "$(go env GOTMPDIR)" = "$BUILD_WORKSPACE/tmp"
    test "$(go env GOMODCACHE)" = "$HOME/retained-modules"
    echo "$BUILD_WORKSPACE" > "$HOME/go-workspace"
    GOTOOLCHAIN=local GOPROXY=off go build -o "$BUILD_WORKSPACE/probe" "$HOME/probe.go"
    "$BUILD_WORKSPACE/probe"
'
[[ ! -e $(cat "$HOME/go-workspace") ]]
rc=0; w run sh -c 'exit 38' || rc=$?; [[ $rc == 38 ]]
# Kill the wrapper but not its child: reaping must respect the inherited lease.
# shellcheck disable=SC2016 # expand inside the build
python3 "$runner" run sh -ec 'echo $$ > "$HOME/child"; echo "$BUILD_WORKSPACE" > "$HOME/alive"; exec sleep 30' &
pid=$!
for ((i=0; i<100; ++i)); do [[ ! -s $HOME/alive ]] || break; sleep .05; done
work=$(cat "$HOME/alive")
kill -KILL "$pid"; wait "$pid" 2>/dev/null || :
w clean; [[ -d $work ]]
kill "$(cat "$HOME/child")"
mkdir "$root/job-not-ours"; ln -s "$HOME" "$root/job-alias"
for ((i=0; i<30; ++i)); do w clean; [[ -e $work ]] || break; sleep .1; done
[[ ! -e $work && -d $root/job-not-ours && -L $root/job-alias ]]
echo 'workspace lifecycle: ok'
