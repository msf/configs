#!/usr/bin/env bash
# Synthetic Lima inventory only. Run on macOS (/bin/cp -c backs vmlab put/run).
set -euo pipefail
vmlab=$(cd "$(dirname "$0")/.." && pwd)/vmlab
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
export VMLAB_STATE=$tmp/state DB=$tmp/db PATH="$tmp/bin:$PATH"
mkdir -p "$tmp/bin" "$DB/vms" "$DB/disks"
touch "$tmp/test.sh"
echo Stopped > "$DB/vms/golden-prod"
cat > "$tmp/bin/limactl" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
[[ $1 != --log-level=error ]] || shift
case $1 in
  list) if [[ $2 == -q ]]; then ls "$DB/vms"; else cat "$DB/vms/$4"; fi ;;
  clone) [[ $4 != "${FAIL_CLONE:-}" && ! -e $DB/vms/$4 ]]; echo Stopped > "$DB/vms/$4" ;;
  start) if [[ ${TERM_START:-0} == 1 ]]; then kill -TERM "$PPID"; fi; [[ ${FAIL_START:-0} == 0 ]]; echo Running > "$DB/vms/$3" ;;
  stop) echo Stopped > "$DB/vms/$3" ;;
  delete) [[ $(cat "$DB/vms/$2") == Stopped ]]; rm "$DB/vms/$2" ;;
  disk) case $2 in
    list) for d in "$DB/disks"/*; do if [[ -e $d ]]; then printf '{"name":"%s"}\n' "${d##*/}"; fi; done ;;
    create) mkdir "$DB/disks/$3" ;;
    delete) rmdir "$DB/disks/$3" ;;
    *) exit 90 ;;
    esac ;;
  shell) if [[ " $* " == *' timeout '* ]]; then exit "${RUN_RC:-0}"; fi ;;
  *) exit 91 ;;
esac
MOCK
chmod +x "$tmp/bin/limactl"
fail() { echo "FAIL: $*" >&2; exit 1; }
expect_rc() { local rc=$1 got=0; shift; "$@" || got=$?; [[ $got == "$rc" ]] || fail "$*: expected $rc got $got"; }

echo fixture > "$tmp/input"
"$vmlab" once --input "$tmp/input" -- "$tmp/test.sh" arg
RUN_RC=17 expect_rc 17 "$vmlab" once --disk 0 -- "$tmp/test.sh"
FAIL_START=1 expect_rc 1 "$vmlab" once -- "$tmp/test.sh"
TERM_START=1 expect_rc 143 "$vmlab" once -- "$tmp/test.sh"
FAIL_START=1 expect_rc 1 "$vmlab" new interactive
[[ $(ls "$DB/vms") == golden-prod && -z $(ls "$DB/disks") ]] || fail leftovers
[[ $(find "$VMLAB_STATE" -name 'run-*.log' | wc -l) -eq 2 ]] || fail logs
# The failed second half owns a disk but not a VM. Both sides are unwound.
FAIL_CLONE=t-ab-b expect_rc 1 "$vmlab" ab ab "$tmp/test.sh" "$tmp" "$tmp"
[[ $(ls "$DB/vms") == golden-prod && -z $(ls "$DB/disks") ]] || fail 'A/B leftovers'
# A pre-existing same-name disk must neither be adopted nor removed.
mkdir "$DB/disks/t-ab-b-data"
expect_rc 1 "$vmlab" ab ab "$tmp/test.sh" "$tmp" "$tmp"
[[ -d $DB/disks/t-ab-b-data && $(ls "$DB/vms") == golden-prod ]] || fail collision

"$vmlab" new old
"$vmlab" new busy
"$vmlab" new retained
"$vmlab" keep retained
for vm in t-old t-retained t-legacy; do echo Stopped > "$DB/vms/$vm"; done
mkdir "$DB/disks/t-legacy-data"
"$vmlab" gc --hours 0
[[ -e $DB/vms/t-old ]] || fail 'gc preview changed inventory'
"$vmlab" gc --hours 0 --yes
[[ ! -e $DB/vms/t-old && ! -e $DB/disks/t-old-data ]] || fail 'eligible clone not reclaimed'
for vm in t-busy t-retained t-legacy; do
  [[ -e $DB/vms/$vm && -d $DB/disks/$vm-data ]] || fail "unsafe GC: $vm"
done
[[ -d $DB/disks/t-ab-b-data ]] || fail 'orphan disk removed'
echo 'ok: scoped cleanup, failure, collision, retention, GC'
