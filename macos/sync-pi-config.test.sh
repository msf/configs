#!/usr/bin/env bash
# Exercise the sender and receiver with disposable homes and mocked VM transports/npm.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
sync_args=("$@")
export FIXTURE_BACKEND=lima FIXTURE_INSTANCE=linux-dev
case ${1:-} in
	--orb)
		FIXTURE_BACKEND=orb
		FIXTURE_INSTANCE=${2:-dev}
		;;
	--lima) FIXTURE_INSTANCE=${2:-linux-dev} ;;
	"") ;;
	*) FIXTURE_INSTANCE=$1 ;;
esac
fixture=$(mktemp -d)
trap 'rm -rf "$fixture"' EXIT
export HOME="$fixture/host" FIXTURE_GUEST_HOME="$fixture/guest"
export FIXTURE_TAR
FIXTURE_TAR=$(command -v tar)
export PATH="$fixture/bin:$PATH"
script="$HOME/configs/macos/sync-pi-config.sh"
tools="$HOME/configs/ai-agents/tools"
mkdir -p "$tools" "$(dirname "$script")" "$fixture/bin" "$FIXTURE_GUEST_HOME/.pi/agent"
cp "$repo/macos/sync-pi-config.sh" "$script"
cp "$repo/macos/sync-pi-vm.sh" "$(dirname "$script")/"
cp "$repo/ai-agents/tools/"{apply,lib,package-patches}.sh "$tools/"
cat >"$tools/manifest.txt" <<'MANIFEST'
skill probe
pskill private-probe
mirror .pi/agent/settings.json
mirror .pi/agent/models.json
mirror .pi/agent/auth.json
mirror .pi/agent/secrets
repo .pi/agent/extensions/probe ai-agents/tools/extensions/probe
repo .pi/agent/AGENTS.md ai-agents/instructions.md
pmirror .pi/agent/mcp.json
home .pi/agent-lean/auth.json .pi/agent/auth.json
mirror .claude/settings.json
MANIFEST
mkdir -p "$HOME/configs/ai-agents/"{skills/probe,home/.pi/agent,tools/extensions/probe/node_modules} \
	"$HOME/configs-private/"{skills/private-probe,home/.pi/agent}
printf 'public skill\n' >"$HOME/configs/ai-agents/skills/probe/SKILL.md"
printf 'private skill\n' >"$HOME/configs-private/skills/private-probe/SKILL.md"
printf 'instructions\n' >"$HOME/configs/ai-agents/instructions.md"
printf 'extension\n' >"$tools/extensions/probe/index.ts"
printf 'mac-native\n' >"$tools/extensions/probe/node_modules/mac-only"
printf '{}\n' >"$tools/extensions/probe/package-lock.json"
printf '{"defaultModel":"fixture","shellPath":"%s/bin/bash"}\n' "$HOME" \
	>"$HOME/configs/ai-agents/home/.pi/agent/settings.json"
printf '{"providers":{"local":{"baseUrl":"http://localhost:8090/v1"}}}\n' \
	>"$HOME/configs/ai-agents/home/.pi/agent/models.json"
printf '{"mcpServers":{}}\n' >"$HOME/configs-private/home/.pi/agent/mcp.json"
printf '{"providers":{"local":{"baseUrl":"http://guest-custom:1234/v1"}}}\n' \
	>"$FIXTURE_GUEST_HOME/.pi/agent/models.json"
printf 'guest credentials\n' >"$FIXTURE_GUEST_HOME/.pi/agent/auth.json"
mkdir -p "$FIXTURE_GUEST_HOME/configs" "$FIXTURE_GUEST_HOME/.pi/agent/browser-read/profile"
printf 'guest checkout\n' >"$FIXTURE_GUEST_HOME/configs/sentinel"
printf 'cookies\n' >"$FIXTURE_GUEST_HOME/.pi/agent/browser-read/profile/sentinel"
cat >"$fixture/bin/limactl" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
case $1 in
shell)
	shift
	[[ $1 == --workdir=/ ]]; shift
	[[ $FIXTURE_BACKEND == lima && $1 == "$FIXTURE_INSTANCE" ]]; shift
	[[ $1 == -- ]]; shift
	HOME="$FIXTURE_GUEST_HOME" exec "$@"
	;;
copy)
	shift
	[[ $1 == --backend=scp ]]; shift
	[[ ${FAIL_COPY:-0} == 0 ]] || exit 9
	cp -- "$1" "${2#*:}"
	;;
*) exit 2 ;;
esac
MOCK
cat >"$fixture/bin/orb" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
[[ $FIXTURE_BACKEND == orb && $1 == -m && $2 == "$FIXTURE_INSTANCE" ]]
shift 2
[[ $1 == -w && $2 == / ]]
shift 2
[[ ${3:-} != 'cat > "$1"' || ${FAIL_COPY:-0} == 0 ]] || exit 9
HOME="$FIXTURE_GUEST_HOME" exec "$@"
MOCK
cat >"$fixture/bin/tar" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
# BSD tar hides AppleDouble entries when extracting locally; check the sender's
# environment instead, since only the real Linux receiver exposes those entries.
if [[ $1 == -czf && ${COPYFILE_DISABLE:-0} != 1 ]]; then
	printf 'FAIL: archive creation must disable macOS metadata\n' >&2
	exit 1
fi
exec "$FIXTURE_TAR" "$@"
MOCK
cat >"$fixture/bin/npm" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
[[ ${FAIL_NPM:-0} == 0 ]] || exit 9
mkdir -p node_modules
printf 'linux-native\n' >node_modules/linux-only
MOCK
cat >"$fixture/bin/pi" <<'MOCK'
#!/usr/bin/env bash
[[ $* == 'update --extensions' ]]
MOCK
printf '#!/usr/bin/env bash\nexit 0\n' >"$fixture/bin/flock"
printf '#!/usr/bin/env bash\nshift 2\nexec "$@"\n' >"$fixture/bin/timeout"
chmod +x "$fixture/bin/"*
run_sync() { bash "$script" "${sync_args[@]}" >"$fixture/output" 2>&1; }
run_sync || {
	tail -40 "$fixture/output"
	exit 1
}
state="$FIXTURE_GUEST_HOME/.local/state/pi-config-sync"
agent="$FIXTURE_GUEST_HOME/.pi/agent"
[[ $(jq -r .shellPath "$agent/settings.json") == "$FIXTURE_GUEST_HOME/bin/bash" ]]
[[ $(jq -r .providers.local.baseUrl "$agent/models.json") == http://guest-custom:1234/v1 ]]
[[ -f $FIXTURE_GUEST_HOME/.agents/skills/probe/SKILL.md ]]
[[ -f $FIXTURE_GUEST_HOME/.agents/skills/private-probe/SKILL.md ]]
[[ -f $agent/mcp.json && -f $agent/AGENTS.md ]]
[[ -f $agent/extensions/probe/node_modules/linux-only ]]
[[ -f $state/current/configs/ai-agents/tools/manifest.txt ]]
[[ ! -e $agent/extensions/probe/node_modules/mac-only ]]
[[ ! -e $FIXTURE_GUEST_HOME/.claude && ! -e $FIXTURE_GUEST_HOME/.codex ]]
[[ $(<"$agent/auth.json") == 'guest credentials' ]]
[[ $(<"$agent/browser-read/profile/sentinel") == cookies ]]
[[ $(<"$FIXTURE_GUEST_HOME/configs/sentinel") == 'guest checkout' ]]
[[ ! -e $state/current/configs/ai-agents/home/.pi/agent/auth.json ]]
[[ ! -e $state/current/configs/ai-agents/home/.pi/agent/secrets ]]
[[ ! -e $state/current/configs/ai-agents/home/.pi/agent/._settings.json ]]
run_sync
printf 'PASS: syncs public/private resources, remaps JSON paths, rebuilds dependencies; repeatable and scoped\n'

host_address=host.lima.internal
[[ $FIXTURE_BACKEND != orb ]] || host_address=host.orb.internal
for source_host in localhost 127.0.0.1 localhost.example; do
	rm "$agent/models.json"
	jq -n --arg url "http://$source_host:8090/v1" '{providers:{local:{baseUrl:$url}}}' \
		>"$HOME/configs/ai-agents/home/.pi/agent/models.json"
	run_sync
	expected_host=$host_address
	[[ $source_host != localhost.example ]] || expected_host=$source_host
	[[ $(jq -r .providers.local.baseUrl "$agent/models.json") == "http://$expected_host:8090/v1" ]]
done
printf 'PASS: maps fresh loopback model URLs to the selected VM host without rewriting other hostnames\n'

# Resolve host selectors and dormant entries before sending to a differently named guest.
export AGENTS_HOST=work
printf 'work private-probe\n' >"$tools/dormant.txt"
printf 'repo .pi/agent/work-only ai-agents/instructions.md @work\nrepo .pi/agent/personal-only ai-agents/missing @!work\n' >>"$tools/manifest.txt"
run_sync
[[ -f $agent/work-only && ! -e $agent/personal-only ]]
[[ ! -L $FIXTURE_GUEST_HOME/.agents/skills/private-probe ]]
if grep -q '@work\|@!work\|private-probe' "$state/current/configs/ai-agents/tools/manifest.txt"; then exit 1; fi
rm "$tools/dormant.txt"
grep -v ' @' "$tools/manifest.txt" >"$fixture/manifest"
mv "$fixture/manifest" "$tools/manifest.txt"
unset AGENTS_HOST
printf 'PASS: snapshot freezes selected host entries and omits dormant skills\n'
printf 'updated skill\n' >"$HOME/configs/ai-agents/skills/probe/SKILL.md"
mkdir -p "$FIXTURE_GUEST_HOME/.agents/skills/guest-only"
grep -v '^pskill ' "$tools/manifest.txt" >"$fixture/manifest"
mv "$fixture/manifest" "$tools/manifest.txt"
run_sync
[[ $(<"$FIXTURE_GUEST_HOME/.agents/skills/probe/SKILL.md") == 'updated skill' ]]
[[ ! -L $FIXTURE_GUEST_HOME/.agents/skills/private-probe ]]
[[ -d $FIXTURE_GUEST_HOME/.agents/skills/guest-only ]]
printf 'PASS: propagates edits, retires removed snapshot links, preserves guest-only skills\n'
cp -L "$agent/settings.json" "$fixture/original-settings"
printf '{"defaultModel":"changed"}\n' >"$HOME/configs/ai-agents/home/.pi/agent/settings.json"
for failure in FAIL_COPY FAIL_NPM; do
	if env "$failure=1" bash "$script" "${sync_args[@]}" >"$fixture/output" 2>&1; then exit 1; fi
	cmp "$fixture/original-settings" "$agent/settings.json"
done
printf 'invalid\n' >"$HOME/configs/ai-agents/home/.pi/agent/settings.json"
if run_sync; then exit 1; fi
cmp "$fixture/original-settings" "$agent/settings.json"
printf '{}\n' >"$HOME/configs/ai-agents/home/.pi/agent/settings.json"
rm -rf "$HOME/configs/ai-agents/skills/probe"
if run_sync; then exit 1; fi
cmp "$fixture/original-settings" "$agent/settings.json"
if compgen -G "$state/.incoming.*" >/dev/null; then exit 1; fi
for invalid in '../invalid' '--unknown'; do
	if bash "$script" "${sync_args[@]}" "$invalid" >"$fixture/output" 2>&1; then exit 1; fi
done
bash "$script" --help >"$fixture/output" 2>&1
grep -q -- '--orb' "$fixture/output"
printf 'PASS: failed transfer/install and malformed JSON preserve deployed config and clean staging; rejects invalid instance\n'
