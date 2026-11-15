# shellcheck shell=bash
# Shared transport for sync-pi-{auth,config}.sh; source with the caller's arguments.
usage() {
	printf 'Usage: %s [--lima [instance] | --orb [machine]]\n' "$0"
	printf 'Defaults: Lima linux-dev; --orb selects OrbStack dev.\n'
}

backend=lima
instance=linux-dev
case ${1:-} in
	--orb)
		backend=orb
		instance=dev
		shift
		;;
	--lima) shift ;;
	-h | --help)
		usage
		exit 0
		;;
esac
[[ $# -le 1 ]] || {
	usage >&2
	exit 1
}
instance=${1:-$instance}
[[ $instance =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || {
	printf 'Invalid %s machine name.\n' "$backend" >&2
	exit 1
}

if [[ $backend == orb ]]; then
	guest_command=(orb -m "$instance" -w /)
else
	guest_command=(limactl shell --workdir=/ "$instance" --)
fi

copy_to_guest() {
	local source=$1 destination=$2
	if [[ $backend == orb ]]; then
		# Stream into the receiver's private staging file, including on isolated machines.
		# shellcheck disable=SC2016
		"${guest_command[@]}" bash -c 'cat > "$1"' -- "$destination" <"$source"
	else
		limactl copy --backend=scp "$source" "$instance:$destination"
	fi
}
