"""Dispatch EC noise experiments through a Google Drive queue."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
import sys
import tempfile
import time

try:
    from ntpath import isreserved as is_windows_reserved
except ImportError:
    def is_windows_reserved(name):
        return PureWindowsPath(name).is_reserved()


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FASTMRI_DATA_FOLDER_ID = "1u5giORxvFtd3goZf7uo25v7ShW7Ey83Z"
COLAB_NOTEBOOKS_FOLDER_ID = "1K2nk5JStvzpGp_cAxhJACwqugID5RXs9"
AUTO_DIR_NAME = "ec_noise_ssl_auto"
STATE_FILE = PROJECT_ROOT / ".auto_state.json"
NOTEBOOK_PATH = PROJECT_ROOT / "colab" / "colab_worker.ipynb"
COLAB_MIME = "application/vnd.google.colaboratory"
FOLDER_MIME = "application/vnd.google-apps.folder"
QUEUE_NAMES = ("jobs", "running", "done")
HEARTBEAT_MAX_AGE = 45
RETRY_DELAYS = (15, 30, 45, 60, 75)
RETRY_ERROR = re.compile(r"rateLimitExceeded|\b(?:403|429|502|503)\b", re.IGNORECASE)
CREATED_ID = re.compile(
    r"^(?:Created folder|Uploaded): .* \(ID: ([A-Za-z0-9_-]+)\)$", re.MULTILINE
)


def job_id_arg(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value) or not safe_filename(value):
        raise argparse.ArgumentTypeError("job_id must be a Windows-safe name using letters, digits, ._-.")
    return value


def safe_filename(name):
    return (
        bool(name)
        and not name.endswith((".", " "))
        and not re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
        and not is_windows_reserved(name)
    )


def gdrive(*args, deadline=None, recover=None):
    executable = shutil.which("gdrive") or "gdrive"
    command = [executable, "--json", *map(str, args)]
    for attempt in range(len(RETRY_DELAYS) + 1):
        timeout = None if deadline is None else deadline - time.monotonic()
        if timeout is not None and timeout <= 0:
            raise TimeoutError
        try:
            result = subprocess.run(
                command, capture_output=True, encoding="utf-8-sig", errors="replace", timeout=timeout
            )
        except FileNotFoundError as error:
            raise RuntimeError("gdrive was not found on PATH.") from error
        except subprocess.TimeoutExpired as error:
            raise TimeoutError from error
        if result.returncode == 0:
            return result.stdout.strip()

        error = "\n".join(part for part in (result.stderr.strip(), result.stdout.strip()) if part)
        if attempt == len(RETRY_DELAYS) or not RETRY_ERROR.search(error):
            raise RuntimeError(f"gdrive {' '.join(args[:2])} exited with {result.returncode}: {error}")
        delay = RETRY_DELAYS[attempt]
        if deadline is not None:
            delay = min(delay, max(0, deadline - time.monotonic()))
        print(f"gdrive temporarily unavailable; retrying in {delay:g}s ({attempt + 1}/{len(RETRY_DELAYS)}).",
              file=sys.stderr, flush=True)
        time.sleep(delay)
        if recover is not None and (existing := recover()) is not None:
            # A Drive create may have succeeded even if its response was lost.
            return json.dumps(existing)


def list_items(parent_id, deadline=None):
    items = json.loads(gdrive("readonly", "ls", parent_id, deadline=deadline))
    if items is None:
        return []
    if not isinstance(items, list) or any(
        not isinstance(item, dict)
        or not all(isinstance(item.get(key), str) and item[key] for key in ("id", "name", "mimeType"))
        for item in items
    ):
        raise ValueError("Unexpected gdrive readonly ls JSON. Expected Drive objects with id, name and mimeType.")
    return sorted(items, key=lambda item: item["name"])


def find_item(parent_id, name, *, folder=False, deadline=None):
    matches = [
        item for item in list_items(parent_id, deadline)
        if item["name"] == name and (item["mimeType"] == FOLDER_MIME) == folder
    ]
    if len(matches) > 1:
        raise RuntimeError(f"Drive has multiple items named {name!r} in folder {parent_id}.")
    return matches[0] if matches else None


def created_id(output):
    # This gdrive build prints text for mkdir and upload even with --json.
    if output.startswith("{"):
        return json.loads(output)["id"]
    match = CREATED_ID.search(output)
    if match:
        return match[1]
    raise ValueError(f"Unexpected gdrive create response: {output!r}")


def ensure_folder(parent_id, name):
    def lookup():
        return find_item(parent_id, name, folder=True)

    existing = lookup()
    if existing is not None:
        return existing["id"]
    return created_id(gdrive("mutate", "mkdir", name, "--parent", parent_id, recover=lookup))


def upload(path, parent_id, mime_type):
    return created_id(gdrive(
        "mutate", "upload", path, "--mime-type", mime_type, "--parent", parent_id,
        recover=lambda: find_item(parent_id, path.name),
    ))


def download(file_id, destination, deadline=None):
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / destination.name
        gdrive("readonly", "download", file_id, "--out", staged, deadline=deadline)
        staged.replace(destination)


def read_remote_json(file_id, deadline=None):
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "drive.json"
        download(file_id, path, deadline)
        return json.loads(path.read_text(encoding="utf-8-sig"))


def load_state(*required_keys):
    state = json.loads(STATE_FILE.read_text(encoding="utf-8-sig")) if STATE_FILE.exists() else {}
    if not isinstance(state, dict):
        raise ValueError(f"{STATE_FILE.name} must contain a JSON object.")
    if any(not state.get(key) for key in required_keys):
        raise RuntimeError("Run auto_dispatch.py init to set up the Drive queue first.")
    return state


def save_state(state):
    with tempfile.TemporaryDirectory(dir=STATE_FILE.parent) as temporary:
        staged = Path(temporary) / STATE_FILE.name
        staged.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(STATE_FILE)


def init(_args):
    state = load_state()
    root_id = ensure_folder(FASTMRI_DATA_FOLDER_ID, AUTO_DIR_NAME)
    state["auto_dir_id"] = root_id
    for name in QUEUE_NAMES:
        state[f"{name}_id"] = ensure_folder(root_id, name)
    save_state(state)
    print(f"Initialized {AUTO_DIR_NAME}. Drive folder ID {root_id}")


def upload_notebook(_args):
    state = load_state()
    notebook_id = state.get("notebook_id")
    if not notebook_id:
        existing = find_item(COLAB_NOTEBOOKS_FOLDER_ID, NOTEBOOK_PATH.name)
        notebook_id = existing["id"] if existing else None
    if notebook_id:
        gdrive("mutate", "update", notebook_id, NOTEBOOK_PATH, "--mime-type", COLAB_MIME)
    else:
        notebook_id = upload(NOTEBOOK_PATH, COLAB_NOTEBOOKS_FOLDER_ID, COLAB_MIME)
    url = f"https://colab.research.google.com/drive/{notebook_id}"
    state.update(notebook_id=notebook_id, colab_url=url)
    save_state(state)
    print(f"notebook_id={notebook_id}\ncolab_url={url}")


def status(_args):
    state = load_state("auto_dir_id", "jobs_id", "running_id", "done_id")
    heartbeat_item = find_item(state["auto_dir_id"], "heartbeat.json")
    if heartbeat_item:
        heartbeat = read_remote_json(heartbeat_item["id"])
        age = max(0, time.time() - float(heartbeat["epoch_ts"]))
        online = age <= HEARTBEAT_MAX_AGE and heartbeat["status"] in {"idle", "running"}
        print(json.dumps(heartbeat, ensure_ascii=False, indent=2))
        print(f"Worker {'online' if online else 'offline'} (heartbeat {age:.1f}s ago)")
    else:
        print("Worker offline (heartbeat.json missing)")
    for name in QUEUE_NAMES:
        print(f"{name}/")
        entries = list_items(state[f"{name}_id"])
        for item in entries:
            print(f"  {item['name']}")
        if not entries:
            print("  (empty)")


def submit(args):
    state = load_state("jobs_id", "running_id", "done_id")
    job_id = args.job_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    filename = f"{job_id}.json"
    if (find_item(state["jobs_id"], filename)
            or find_item(state["running_id"], filename)
            or find_item(state["done_id"], job_id, folder=True)):
        raise RuntimeError(f"Job {job_id!r} already exists.")

    keys = ("git_ref", "config", "data_file", "slice_index", "steps", "acceleration",
            "sigma", "r2r_alpha", "device", "note", "status")
    job = {"job_id": job_id, "methods": args.methods}
    job.update({key: getattr(args, key) for key in keys if getattr(args, key) is not None})
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / filename
        path.write_text(json.dumps(job, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        upload(path, state["jobs_id"], "application/json")
    print(job_id)


def wait(args):
    state = load_state("done_id")
    started = time.monotonic()
    deadline = started + args.timeout
    try:
        while True:
            folder = find_item(state["done_id"], args.job_id, folder=True, deadline=deadline)
            marker = find_item(folder["id"], "status.json", deadline=deadline) if folder else None
            if marker:
                outcome = read_remote_json(marker["id"], deadline)["status"]
                print(f"{args.job_id} {outcome}")
                if outcome in {"succeeded", "failed"}:
                    return 0 if outcome == "succeeded" else 2
                raise ValueError(f"Unexpected job status {outcome!r}.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            print(f"Waiting for {args.job_id} ({time.monotonic() - started:.0f}s elapsed)", flush=True)
            time.sleep(min(args.interval, remaining))
    except TimeoutError:
        print(f"Timed out waiting for {args.job_id} after {args.timeout:g}s.", file=sys.stderr)
        return 3


def download_tree(folder_id, directory):
    directory.mkdir(parents=True, exist_ok=True)
    seen_names = set()
    for item in list_items(folder_id):
        name = item["name"]
        if not safe_filename(name) or name.casefold() in seen_names:
            raise ValueError(f"Drive filename {name!r} is unsafe or duplicated in {directory}.")
        seen_names.add(name.casefold())
        destination = directory / name
        if destination.resolve().parent != directory.resolve():
            raise ValueError(f"Download destination escapes {directory}: {destination}")
        if item["mimeType"] == FOLDER_MIME:
            download_tree(item["id"], destination)
        else:
            download(item["id"], destination)


def fetch(args):
    state = load_state("done_id")
    folder = find_item(state["done_id"], args.job_id, folder=True)
    if not folder or not find_item(folder["id"], "status.json"):
        raise RuntimeError(f"Job {args.job_id!r} has no completed result in Drive.")
    output = args.out_dir or PROJECT_ROOT / "outputs" / "remote" / args.job_id
    download_tree(folder["id"], output)
    for name in ("status.json", "results.tsv"):
        path = output / name
        content = path.read_text(encoding="utf-8-sig")
        print(f"\n{path}")
        print(content, end="" if content.endswith("\n") else "\n")


def stop(_args):
    state = load_state("auto_dir_id")
    if not find_item(state["auto_dir_id"], "stop.flag"):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "stop.flag"
            path.touch()
            upload(path, state["auto_dir_id"], "application/octet-stream")
    print("stop.flag is queued.")


def comma_separated_methods(value):
    methods = [part.strip() for part in value.split(",")]
    if any(not re.fullmatch(r"[A-Za-z0-9_]+", method) or not safe_filename(method) for method in methods):
        raise argparse.ArgumentTypeError("Provide comma-separated method names, for example ssdu,echo_noise.")
    if len(methods) != len(set(methods)):
        raise argparse.ArgumentTypeError("List each method only once.")
    return methods


def positive_seconds(value):
    seconds = float(value)
    if not 0 < seconds < float("inf"):
        raise argparse.ArgumentTypeError("Expected a positive number of seconds.")
    return seconds


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Create or discover the Drive queue").set_defaults(run=init)
    commands.add_parser("upload-notebook", help="Upload or update the Colab notebook").set_defaults(run=upload_notebook)
    commands.add_parser("status", help="Show worker heartbeat and queue listings").set_defaults(run=status)
    commands.add_parser("stop", help="Ask the worker to stop after its active job").set_defaults(run=stop)

    submit_parser = commands.add_parser("submit", help="Submit an experiment job")
    submit_parser.set_defaults(run=submit)
    submit_parser.add_argument("--job-id", type=job_id_arg)
    submit_parser.add_argument("--git-ref", default="origin/main")
    submit_parser.add_argument("--config", default="configs/exp_r6_low_snr.yaml")
    submit_parser.add_argument("--data-file", default="/content/drive/MyDrive/fastmri_data/file1000108_3slices.h5")
    submit_parser.add_argument("--slice-index", type=int)
    submit_parser.add_argument("--methods", type=comma_separated_methods, default="echo_noise")
    submit_parser.add_argument("--steps", type=int)
    submit_parser.add_argument("--acceleration", type=float)
    submit_parser.add_argument("--sigma", type=float)
    submit_parser.add_argument("--r2r-alpha", type=float)
    submit_parser.add_argument("--device", default="cuda:0")
    submit_parser.add_argument("--note")
    submit_parser.add_argument("--status")

    wait_parser = commands.add_parser("wait", help="Wait for the final job status")
    wait_parser.set_defaults(run=wait)
    wait_parser.add_argument("job_id", type=job_id_arg)
    wait_parser.add_argument("--interval", type=positive_seconds, default=30)
    wait_parser.add_argument("--timeout", type=positive_seconds, default=1800)

    fetch_parser = commands.add_parser("fetch", help="Download a completed job")
    fetch_parser.set_defaults(run=fetch)
    fetch_parser.add_argument("job_id", type=job_id_arg)
    fetch_parser.add_argument("--out-dir", type=Path)

    args = parser.parse_args()
    try:
        return args.run(args) or 0
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
