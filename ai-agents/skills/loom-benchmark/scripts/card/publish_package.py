#!/usr/bin/env python3
"""Publish a finished package to a Hugging Face org's repo (default org loom-fun): the files loom-fetch needs, with pinned origins, and the card.

  publish_package.py prepare PKG OUT --source ORG/REPO [--loom-fetch EXE]
      Run on the machine that holds the GGUFs (where the package was built). Copies PKG into OUT without weights
      (parameter/, *.gguf) and without build/test leftovers (model_target.json, model_d*.json), points every
      parameter file at its Hugging Face origin (checkpoint = --source; another repo, e.g. a DFlash drafter, gets
      its own origin named after the parameter) at the exact revision the package was validated on (read from the
      HF cache path the file links to), then writes model.json.lock with
      `loom-fetch --update-lock --all-variants` (the local snapshot dirs stand in for the origins: nothing is
      downloaded). OUT is what the repo holds apart from the card.
  publish_package.py upload OUT --repo NAME|ORG/NAME [--org ORG] [--dry-run] [--message MSG] [--card-only] [--parent-commit SHA]
      The target is ORG/NAME: ORG is --org (default loom-fun), NAME the last part of --repo, so the same repo names go
      to another org (the staging flow: --org loom-fun-staging). The card's info.json "repo" must be that target (its
      Quick start fetches from it; make_info.py build --org writes it). --dry-run checks everything and lists what would
      be uploaded, without a token or a network call.
      Uploads OUT (with the card: README.md, info.json, REPORT.md made by make_info.py build + render_card.py)
      and never deletes remote files: full uploads refuse extras absent locally; compose/preserve them first. --card-only uploads just README.md, info.json and REPORT.md, and model.json when it differs from the repo's only in the R9700 preset (`<first>-r9700`, written by make_info.py build --fit from the fit row's "r9700_execution"; anything else differing is refused). --parent-commit SHA (mandatory for an existing repo): the
      repo commit the card was built from (the revision whose info.json you re-read, e.g. `hf download` of it, or
      the Hub API's model sha): the upload fails if the repo has moved since (another worker published), instead
      of overwriting that card; re-read info.json and rebuild. Needs huggingface_hub and a write token (HF_TOKEN or
      ~/.cache/huggingface/token).
      XSJ cards require local programs and exact generated README.md and REPORT.md even for --card-only and
      --dry-run. Current XSJ measurements must match the preset and serve flags from the validated device results
      (fleet/devices by default, or LOOM_DEVICE_RESULTS). A real card-only upload also checks the pinned parent's programs.
      --init-new-repo explicitly creates an absent repo. A nonempty immutable seed SHA, seed-only files and
      one-commit history are required; otherwise stop without uploading. The initial package upload uses that seed
      as its server CAS parent. Writes print JSON {repo,parent_commit,commit,url} from the actual returned CommitInfo;
      verify that pinned commit before reading latest HEAD separately.
"""
import argparse
import json
import os
import glob
import stat
import re
import shutil
import subprocess
import sys

SKIP = re.compile(r"^(parameter(/.*)?|.*\.gguf|model_target\.json|model_d\d+\.json|\.loom-fetch\.lock|\.cache(/.*)?)$")
# The Hub counts a model's downloads by requests to config.json when no registered library applies (hrx-loom isn't one).
# Loom never reads this file: a full fetch requests it once, while our tooling fetches named files and never counts.
STATS = "config.json"
CARD = ("README.md", "info.json", "REPORT.md", STATS)  # upload writes STATS itself
STATS_BODY = {"library": "hrx-loom", "format": "loom-package",
              "note": "Marker so the Hugging Face Hub counts downloads; Loom does not read it."}


def write_stats_marker(out):
    with open(os.path.join(out, STATS), "w", encoding="utf-8") as f:
        json.dump(STATS_BODY, f, indent=2)
        f.write("\n")


def fetch_supports(loom_fetch, flag):
    """Whether this loom-fetch lists FLAG in its --help (hrx-loom 0.1.0 has no --quiet and rejects it); unknown = not supported."""
    try:
        r = subprocess.run([loom_fetch, "--help"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return flag in (r.stdout + r.stderr)


def hf_origin(path):
    """(repo, revision, snapshot dir, file) of a file inside the Hugging Face cache, else None."""
    # Follow the link chain (package -> work dir -> snapshots/REV/file -> blobs/SHA) and stop at the snapshot entry:
    # realpath would land in blobs/, which names no file.
    p = os.path.abspath(path)
    for _ in range(40):
        m = re.search(r"/models--([^/]+)--([^/]+)/snapshots/([0-9a-f]{40})/(.+)$", p)
        if m:
            return f"{m.group(1)}/{m.group(2)}", m.group(3), p[:m.start(4)].rstrip("/"), m.group(4)
        if not os.path.islink(p):
            return None
        p = os.path.normpath(os.path.join(os.path.dirname(p), os.readlink(p)))
    return None


def refuse_dirty(cfgp, allow=False):
    """A package built with generator choices set in the caller's environment (build.py: llm_config generator.dirty_choices) is not
    reproducible from the knowledge base: refuse to publish it (--allow-dirty overrides)."""
    try:
        dirty = (json.load(open(cfgp, encoding="utf-8")).get("generator") or {}).get("dirty_choices") or []
    except (OSError, ValueError):
        return
    if dirty and not allow:
        sys.exit(f"{cfgp}: built with generator choices set in the environment: {', '.join(dirty)}. Rebuild from the knowledge base "
                 f"(scope.json / llm_config choices), or pass --allow-dirty")


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "loom-port-llm", "starter"))
from formats import portable_config  # noqa: E402  (build.py writes llm_config*.json through it too)

# A build-machine path in a file the repo would hold (a config naming /home/<user>/... or /tmp/...): never published.
LOCAL_PATH = re.compile(r"(?<![\w.~-])/(?:home|tmp)/")
TEXT = (".json", ".md", ".loom", ".txt", ".jinja", ".lock")


def publish_problems(out, files):
    """Why the files of OUT about to be uploaded may not be published: weights (parameter/, *.gguf: loom-fetch gets them from
    their origins) or a build-machine path in a text file. [] = none."""
    bad = []
    for f in sorted(files):
        if SKIP.match(f):
            bad.append(f"{f}: weights and build leftovers are not uploaded (publish_package.py prepare leaves them out)")
        elif f.endswith(TEXT):
            with open(os.path.join(out, f), encoding="utf-8", errors="replace") as fh:
                for n, line in enumerate(fh, 1):
                    if LOCAL_PATH.search(line):
                        bad.append(f"{f}:{n}: a build-machine path ({LOCAL_PATH.search(line).group(0)}...): rerun prepare, or rebuild")
                        break
    return bad


def cmd_prepare(a):
    refuse_dirty(os.path.join(a.pkg, "llm_config.json"), a.allow_dirty)
    pkg, out = os.path.abspath(a.pkg), os.path.abspath(a.out)
    shutil.rmtree(out, ignore_errors=True)
    for root, dirs, files in os.walk(pkg):
        rel = os.path.relpath(root, pkg)
        dirs[:] = [d for d in dirs if not SKIP.match(os.path.normpath(os.path.join(rel, d)))]
        for f in files:
            r = os.path.normpath(os.path.join(rel, f))
            if not SKIP.match(r) and not f.endswith(".pyc"):
                os.makedirs(os.path.dirname(os.path.join(out, r)), exist_ok=True)
                shutil.copy2(os.path.join(root, f), os.path.join(out, r))
    card = json.load(open(os.path.join(out, "model.json"), encoding="utf-8"))
    # A catalog package declares origins of its own (the checkpoint its tokenizer comes from, the quantized repo its
    # weights come from) that its files name as @origin/file: they stay, and a weight file keeps the origin name
    # its entry already uses. Only the revisions are pinned to the cache the files were validated from.
    origins, roots, param_repos = dict(card.get("origins", {})), {}, set()
    for variant in card.get("variants", {}).values():
        for service in variant.get("services", {}).values():
            for pname, param in service.get("parameters", {}).items():
                for entry in param.get("files", []):
                    src = hf_origin(os.path.join(pkg, entry["path"]))
                    if src is None:
                        sys.exit(f"{entry['path']}: not a file of the Hugging Face cache; loom-fetch could not acquire it")
                    repo, rev, snap, fname = src
                    declared = re.match(r"@([^/]+)/", entry.get("origin", ""))
                    declared = declared.group(1) if declared and origins.get(declared.group(1), {}).get("repository") == repo else None
                    name = declared or ("checkpoint" if repo == a.source else ("drafter" if pname in ("draft", "drafter") else pname))
                    if not declared and name in origins and origins[name]["repository"] != repo:
                        name = f"{name}_{len(origins)}"
                    origins[name] = {**origins.get(name, {}), "kind": "hf", "repository": repo, "revision": rev}
                    param_repos.add(repo)
                    roots[name] = snap
                    entry["origin"] = f"@{name}/{fname}"
    if a.source not in param_repos:
        sys.exit(f"no parameter file comes from {a.source}")
    card["origins"] = origins
    with open(os.path.join(out, "model.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, indent=1)
        f.write("\n")
    # Saved generator configs are shipped too; none should retain build-machine paths.
    cfg_paths = [*sorted(glob.glob(os.path.join(out, "llm_config*.json"))),   # every program set's (llm_config_r9700.json)
                 *sorted(glob.glob(os.path.join(out, "gen", "*cfg.json")))]
    for cfgp in cfg_paths:
        with open(cfgp, encoding="utf-8") as f:
            cfg = portable_config(json.load(f))
        with open(cfgp, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=1)
    cmd = [a.loom_fetch, os.path.join(out, "model.json"), "--update-lock", "--all-variants", "--no-input",
           *(["--quiet"] if fetch_supports(a.loom_fetch, "--quiet") else []),
           *[f"--origin={n}={r}" for n, r in roots.items()]]
    subprocess.run(cmd, check=True)
    transient_lock = os.path.join(out, ".loom-fetch.lock")
    if os.path.lexists(transient_lock):
        lock_stat = os.lstat(transient_lock)
        if not stat.S_ISREG(lock_stat.st_mode) or lock_stat.st_size:
            sys.exit(f"refusing unexpected transient fetch lock: {transient_lock}")
        os.unlink(transient_lock)
    lock = json.load(open(os.path.join(out, "model.json.lock"), encoding="utf-8"))
    print(f"prepared {out}: origins {json.dumps(origins)}; lock: {len(lock.get('files', []))} files")


STRAY = re.compile(r"^(ev_[\w.-]+\.json|\.loom-fetch\.lock)$")   # working files, never part of a card repo


DEFAULT_ORG = "loom-fun"


def target_repo(org, repo):
    """ORG/NAME: the org (default loom-fun) and the name part of --repo (NAME or any ORG/NAME)."""
    return f"{org or DEFAULT_ORG}/{repo.split('/')[-1]}"


def check_xsj_configuration(out, info, programs):
    """Check the Quick start and the actual preset against the current, qualified device row."""
    import card_lib
    from make_info import device_meta

    current = {}
    for gpu, dev in info["devices"].items():
        if not card_lib.xsj_enabled(gpu):
            continue
        perf = dev.get("performance") or {}
        baselines = (perf.get("baselines") or {}).values()
        rows = [*perf.get("sessions", []), *(b["session"] for b in baselines), *(dev.get("gates") or {}).values()]
        runs = {info["sources"][row["source"]]["run"] for row in rows if row.get("programs_sha256") == programs}
        if runs:
            current[gpu] = runs
    if not current:
        return  # Historical gates are explicitly marked as evidence for different programs.

    results = card_lib.load_device_results()
    package = card_lib.load_package(out)
    model, facts = package["model"], card_lib.package_facts(package)
    slug = info["repo"].split("/")[-1]
    for gpu, runs in current.items():
        doc = results.get(gpu, {})
        entry = doc.get("models", {}).get(slug) or {}
        qualified = set()
        for ev in entry.get("evidence") or []:
            session = (ev.get("performance") or {}).get("session")
            for row in [*(ev.get("gates") or []), *([session] if session else [])]:
                if row.get("programs_sha256") == programs:
                    qualified.add(row["source"]["run"])
        if not entry.get("fits") or not runs <= qualified:
            sys.exit(f"{out}: {gpu} XSJ publication requires qualified device results for {slug} and its current runs")

        if not model.get("presets") or not card_lib.GPUS[gpu].get("preset_suffix"):
            sys.exit(f"{out}/model.json: {gpu} XSJ publication requires a named device preset")
        name = card_lib.gpu_preset_name(model, gpu)
        base_gpu = doc.get("same_programs_as")
        base = f"{next(iter(model['presets']))}{card_lib.GPUS[base_gpu].get('preset_suffix', '')}" if base_gpu in card_lib.GPUS else None
        execution = {"context_capacity": entry["max_context"], **(entry.get("execution") or {})}
        expected = card_lib.with_device_preset(model, gpu, execution, base)["presets"][name]
        if model["presets"].get(name) != expected:
            sys.exit(f"{out}/model.json: {name} differs from the qualified XSJ preset")

        meta = device_meta(gpu, doc, entry, facts["features"], facts.get("weight_bytes"), facts.get("sdk"))
        device = (doc.get("serve") or {}).get("device", card_lib.QUICK_START_DEVICE)
        quick = {"preset": name, "device": device, "args": meta["serve_args"]}
        dev = info["devices"][gpu]
        if (dev.get("quick_start") != quick or card_lib.quick_start(info, facts, gpu) != quick
                or dev.get("serve_args") != meta["serve_args"] or dev.get("served_context") != meta.get("served_context")):
            sys.exit(f"{out}/info.json: {gpu} Quick start or serving settings differ from qualified XSJ device results")


def check_card_text(out, repo=None):
    """Refuse to publish a card whose free text is not template output or a short factual caveat, or whose repo is
    not the one it is published to (its Quick start fetches from info.json's repo)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import card_lib
    path = os.path.join(out, "info.json")
    info = card_lib.load_json(path)
    card_lib.require_valid(info, path)
    programs = None
    if any(src["kind"] == "xsj" for src in info["sources"].values()):
        programs = card_lib.programs_sha256(out)
        if not programs:
            sys.exit(f"{path}: XSJ publication requires the local package's program/*.loom files")
        card_lib.require_valid(info, path, programs=programs)
    if repo and info.get("repo") != repo:
        sys.exit(f"info.json is the card of {info.get('repo')}, not {repo}: rebuild it with make_info.py build --org "
                 f"{repo.split('/')[0]} (the Quick start fetches from the card's repo)")
    if info.get("report") != "generated":
        sys.exit("info.json: only a generated REPORT.md is published (an attached, hand-written report is narrative)")
    if programs:
        import render_card

        check_xsj_configuration(out, card_lib.normalize(info), programs)
        for name, render in (("README.md", render_card.render), ("REPORT.md", render_card.render_report)):
            path = os.path.join(out, name)
            if os.path.isfile(path):
                with open(path, "rb") as f:
                    if f.read() == render(out).encode("utf-8"):
                        continue
            sys.exit(f"{path}: missing or stale generated XSJ card text; rerun render_card.py")
    return programs


def card_model(a, api):
    """["model.json"] when a card-only upload must carry it: the local model.json differs from the repo's only in the R9700
    preset (`<first>-r9700`, written by make_info.py build --fit from the fit row's r9700_execution: a serving setting of the
    card, not a program or weight change); [] when they are the same. Anything else differing is refused (a stale or other build)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import card_lib
    from huggingface_hub import hf_hub_download
    local = card_lib.load_json(os.path.join(a.out, "model.json"))
    remote = card_lib.load_json(hf_hub_download(a.repo, "model.json", revision=a.parent_commit))
    alts = {card_lib.gpu_preset_name(local, g) for g in card_lib.GPUS if card_lib.GPUS[g].get("preset_suffix")}   # every GPU's own preset
    alt = ", ".join(sorted(alts))
    strip = lambda m: {**m, "presets": {k: v for k, v in m["presets"].items() if k not in alts}}
    if strip(local) != strip(remote):
        sys.exit(f"{a.out}/model.json differs from {a.repo}'s beyond the {alt} preset: --card-only uploads no other model.json change "
                 "(publish the whole package)")
    return [] if local == remote else ["model.json"]


def parse_upload_receipt(output, repo, parent_commit, endpoint=None):
    """Validate the uploader's exact returned commit; never infer it from a later HEAD."""
    endpoint = endpoint or os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    try:
        receipt = json.loads(output)
        if not isinstance(receipt, dict):
            raise ValueError("not an object")
        commit = receipt.get("commit")
        if (not isinstance(parent_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", parent_commit)
                or receipt.get("repo") != repo or receipt.get("parent_commit") != parent_commit
                or not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit)
                or receipt.get("url") != f"{endpoint.rstrip('/')}/{repo}/commit/{commit}"):
            raise ValueError("receipt fields differ from the expected upload")
    except (ValueError, TypeError, AttributeError) as e:
        raise ValueError("invalid/missing returned commit receipt; write may have occurred; reconcile before retry") from e
    return receipt


def cmd_upload(a):
    a.repo = target_repo(a.org, a.repo)
    xsj_programs = check_card_text(a.out, a.repo)
    write_stats_marker(a.out)
    local = {os.path.relpath(os.path.join(r, f), a.out).replace(os.sep, "/") for r, _, fs in os.walk(a.out) for f in fs}
    bad = publish_problems(a.out, [f for f in local if not a.card_only or f in CARD or f == "model.json"])
    if bad:
        sys.exit("refusing to upload " + a.out + ":\n  " + "\n  ".join(bad))
    if a.dry_run:
        files = sorted(f for f in local if not a.card_only or f in CARD)
        print(f"dry run: would upload {len(files)} files to https://huggingface.co/{a.repo}"
              + (" (card only)" if a.card_only else "") + ": " + ", ".join(files[:12]) + (" ..." if len(files) > 12 else ""))
        return
    if bool(a.parent_commit) == bool(a.init_new_repo):
        sys.exit("upload: provide exactly one of --parent-commit (existing repo) or --init-new-repo (absent repo)")
    if a.parent_commit and not re.fullmatch(r"[0-9a-f]{40}", a.parent_commit):
        sys.exit("--parent-commit must be an immutable 40 lowercase hex commit")
    if a.card_only and a.init_new_repo:
        sys.exit("--init-new-repo requires a complete package, not --card-only")
    missing = [f for f in (CARD if a.card_only else ("model.json", "model.json.lock", "llm_config.json", *CARD))
               if not os.path.isfile(os.path.join(a.out, f))]
    if missing:
        sys.exit(f"package files missing in {a.out}: {missing}")
    if not a.card_only:
        refuse_dirty(os.path.join(a.out, "llm_config.json"), a.allow_dirty)
    from huggingface_hub import HfApi
    api = HfApi()
    parent = a.parent_commit
    if a.init_new_repo:
        from huggingface_hub.errors import RepositoryNotFoundError
        try:
            api.model_info(a.repo)
        except RepositoryNotFoundError:
            api.create_repo(a.repo, repo_type="model", exist_ok=False)
        else:
            sys.exit("--init-new-repo: repo already exists; review its parent and use --parent-commit")
        try:
            seed = api.model_info(a.repo, files_metadata=True)
        except RepositoryNotFoundError:
            sys.exit("new repo has no readable CAS seed; initialization stopped, no package uploaded")
        parent = seed.sha
        seed_files = {s.rfilename for s in seed.siblings}
        if not isinstance(parent, str) or not re.fullmatch(r"[0-9a-f]{40}", parent) or seed_files - {".gitattributes"}:
            sys.exit("new repo has no verifiable seed-only CAS parent; initialization stopped, no package uploaded")
        commits = api.list_repo_commits(a.repo)
        if len(commits) != 1 or commits[0].commit_id != parent:
            sys.exit("new repo moved beyond its initial seed; initialization stopped, no package uploaded")
        current = seed
    else:
        current = api.model_info(a.repo, files_metadata=True)
        if current.sha != parent:
            sys.exit(f"{a.repo}: target moved from reviewed {parent} to {current.sha}; refresh, recompose and recheck")
    remote = {s.rfilename for s in current.siblings}
    if a.card_only:
        if xsj_programs:
            from card_lib import programs_sha256
            from huggingface_hub import snapshot_download

            snapshot = snapshot_download(a.repo, revision=parent, allow_patterns=["program/*.loom"])
            if programs_sha256(snapshot) != xsj_programs:
                sys.exit(f"{a.repo}@{parent}: target programs differ from the package carrying XSJ evidence")
        files = list(CARD) + card_model(a, api)
    else:
        extras = sorted(remote - local - {".gitattributes"})
        if extras:
            sys.exit(f"remote files absent locally: {extras}; compose/preserve them first, deletion is not supported")
        files = None
    # No retry and no delete_patterns: a CAS conflict must return to composition/review.
    result = api.upload_folder(repo_id=a.repo, folder_path=a.out, allow_patterns=files,
                               commit_message=a.message or ("Card" if a.card_only else "Loom package and card"),
                               parent_commit=parent)
    commit, url = getattr(result, "oid", None), getattr(result, "commit_url", None)
    try:
        receipt = parse_upload_receipt(json.dumps({"repo": a.repo, "parent_commit": parent, "commit": commit, "url": url}),
                                       a.repo, parent, api.endpoint)
    except ValueError as e:
        sys.exit(str(e))
    print(json.dumps(receipt, sort_keys=True))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("pkg"); p.add_argument("out")
    p.add_argument("--source", required=True, help="the GGUF repo the checkpoint comes from")
    p.add_argument("--loom-fetch", default="loom-fetch")
    p.add_argument("--allow-dirty", action="store_true", help="publish a package built with generator choices set in the environment")
    u = sub.add_parser("upload")
    u.add_argument("out"); u.add_argument("--repo", required=True, help="NAME or ORG/NAME (the name part is used)")
    u.add_argument("--org", default=DEFAULT_ORG, help=f"the Hugging Face org to publish to (default {DEFAULT_ORG}; staging: loom-fun-staging)")
    u.add_argument("--dry-run", action="store_true", help="check the card and list what would be uploaded; no token, no network")
    u.add_argument("--message"); u.add_argument("--card-only", action="store_true")
    u.add_argument("--allow-dirty", action="store_true", help="upload a package built with generator choices set in the environment")
    u.add_argument("--parent-commit", help="fail unless the repo's main is still this commit (the one the card was "
                   "built from): concurrent publishes fail instead of overwriting each other")
    u.add_argument("--init-new-repo", action="store_true", help="explicitly create an absent repo; upload only with its verified seed commit as CAS parent")
    a = ap.parse_args(argv)
    {"prepare": cmd_prepare, "upload": cmd_upload}[a.cmd](a)


if __name__ == "__main__":
    main()
