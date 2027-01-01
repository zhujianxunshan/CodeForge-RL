"""Judge a Python submission in fresh, resource-limited Linux containers."""

import json
import math
import os
import re
import selectors
import subprocess
import time
import uuid

from .io import judge_options

_IMAGE = "python:3.12-alpine"
_STARTUP = 30.0
_MAX_SOURCE = 128 * 1024
_MAX_INPUT = 1024 * 1024
_MAX_OUTPUT = 64 * 1024
_READY = b"CF_READY\n"

# Only the container's Python interpreter sees or compiles the candidate.
# Exact unbuffered reads also leave stdin intact for programs using os.read.
_RUNNER = """import os, sys
def receive(size):
    data = bytearray()
    while len(data) < size:
        chunk = os.read(0, size - len(data))
        if not chunk:
            raise ValueError("incomplete source")
        data.extend(chunk)
    return bytes(data)
print("CF_READY", flush=True)
source = receive(int.from_bytes(receive(4), "big"))
with open("solution.py", "xb") as file:
    file.write(source)
os.execv(sys.executable, [sys.executable, "-I", "-B", "-u", "solution.py"])
"""


def _control(*args):
    """Run a Docker management command without exposing daemon diagnostics."""
    try:
        result = subprocess.run(
            ["docker", *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=_STARTUP,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("Docker unavailable or unresponsive") from exc
    if result.returncode:
        raise RuntimeError(
            f"Docker {args[0]} failed. Check the daemon, local image and resource limits."
        )
    return result.stdout


def _create_args(image, name):
    # Override Docker client proxy defaults so no proxy credentials are forwarded.
    proxies = ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "NO_PROXY", "ALL_PROXY")
    return [
        "create",
        "--pull=never",
        "--name",
        name,
        "--interactive",
        "--network=none",
        "--read-only",
        "--user=65534:65534",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=32",
        "--memory=256m",
        "--memory-swap=256m",
        "--cpus=1",
        "--ulimit=nofile=64:64",
        "--ulimit=fsize=1048576:1048576",
        "--ulimit=core=0:0",
        "--log-driver=none",
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
        "--workdir=/tmp",
        *(f"--env={key}=" for env in proxies for key in (env, env.lower())),
        "--entrypoint=python",
        image,
        "-I",
        "-B",
        "-u",
        "-c",
        _RUNNER,
    ]


def _exchange(process, payload, timeout, max_output=_MAX_OUTPUT):
    """Stream all three pipes concurrently. Bound the sum of stdout and stderr."""
    deadline = time.monotonic() + _STARTUP
    ready = False
    output = bytearray()
    remaining = memoryview(payload)
    budget = max_output + len(_READY)
    with selectors.DefaultSelector() as selector:
        for pipe in (process.stdout, process.stderr):
            os.set_blocking(pipe.fileno(), False)
            selector.register(pipe, selectors.EVENT_READ)
        while selector.get_map():
            if time.monotonic() >= deadline:
                if not ready:
                    raise RuntimeError("Container did not start in time")
                return "timeout", b""
            for key, _ in selector.select(max(0.0, deadline - time.monotonic())):
                pipe = key.fileobj
                if pipe is process.stdin:
                    try:
                        sent = os.write(pipe.fileno(), remaining[:16384])
                        remaining = remaining[sent:]
                    except BlockingIOError:
                        continue
                    except BrokenPipeError:
                        remaining = remaining[:0]
                    if not remaining:
                        selector.unregister(pipe)
                        pipe.close()
                    continue
                try:
                    data = os.read(pipe.fileno(), 16384)
                except BlockingIOError:
                    continue
                if not data:
                    selector.unregister(pipe)
                    continue
                budget -= len(data)
                if budget < 0:
                    if not ready:
                        raise RuntimeError("Excess output during container startup")
                    return "output_limit", b""
                if pipe is process.stdout:
                    output.extend(data)
                    if not ready and len(output) >= len(_READY):
                        if not output.startswith(_READY):
                            raise RuntimeError("Unexpected container startup output")
                        del output[: len(_READY)]
                        ready = True
                        deadline = time.monotonic() + timeout
                        os.set_blocking(process.stdin.fileno(), False)
                        selector.register(process.stdin, selectors.EVENT_WRITE)
    if not ready:
        raise RuntimeError("Container did not start the Python judge")
    try:
        process.wait(timeout=max(0.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        return "timeout", b""
    return "completed", bytes(output)


def _run_case(image, timeout, source, case_input, *, max_output=_MAX_OUTPUT):
    name = "codeforge-" + uuid.uuid4().hex
    payload = len(source).to_bytes(4, "big") + source + case_input
    try:
        _control(*_create_args(image, name))
    except RuntimeError as exc:
        # The daemon may have completed creation before a lost response.
        if isinstance(exc.__cause__, subprocess.TimeoutExpired):
            try:
                _control("rm", "--force", "--volumes", name)
            except RuntimeError:
                raise RuntimeError(f"Check Docker for a leftover container {name}") from exc
        raise
    try:
        with subprocess.Popen(
            ["docker", "start", "--attach", "--interactive", name],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        ) as process:
            try:
                status, output = _exchange(process, payload, timeout, max_output)
            finally:
                if process.poll() is None:
                    process.kill()
        if status != "completed":
            return status, b""
        state = json.loads(_control("inspect", "--format={{json .State}}", name))
        if state["Status"] != "exited" or state.get("Error"):
            raise RuntimeError("Docker could not complete the run")
        if state["ExitCode"] != 0 or state.get("OOMKilled"):
            return "runtime_error", b""
        if process.returncode != 0:
            raise RuntimeError("Docker failed while reading program output")
        return "completed", output
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("Failed to communicate with Docker") from exc
    finally:
        try:
            _control("rm", "--force", "--volumes", name)
        except RuntimeError as exc:
            raise RuntimeError(f"Check Docker for a leftover container {name}") from exc


def _excerpt(value):
    return json.dumps(value[:512] + ("..." if len(value) > 512 else ""))


class DockerJudge:
    """Run public cases before hidden cases and expose only public feedback."""

    def __init__(self, image=_IMAGE, timeout=3.0):
        if not image or image.startswith("-") or any(ch.isspace() for ch in image):
            raise ValueError("Expected a local Docker image reference")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        self.image = image
        self.timeout = timeout

    def preflight(self):
        """Check the daemon and pin a local image before loading any model."""
        image_id = _control("image", "inspect", "--format={{.Id}}", self.image).strip()
        if not re.fullmatch(b"sha256:[a-f0-9]{64}", image_id):
            raise RuntimeError("Docker returned an invalid image ID")
        self.image = image_id.decode("ascii")

    def __call__(self, task, code):
        fold, limit = judge_options(task)
        max_output = limit * 1024
        source = code.encode("utf-8")
        hidden_only = task.get("split") in ("dev", "test") and task["public"] == []
        if not task["public"] and not (hidden_only and task["hidden"]):
            raise ValueError("Expected public cases or a hidden-only evaluation catalog")
        if not code.strip() or len(source) > _MAX_SOURCE:
            return {
                "status": "runtime_error",
                "public_ok": hidden_only,
                "feedback": "" if hidden_only else "Empty program or source exceeds 128 KiB",
            }
        function = "python_entry" in task
        if function:
            from .function_tasks import harness

            source = harness(task, code)
        for group in ("public", "hidden"):
            for case in task[group]:
                given = b"" if function else case["input"].encode("utf-8")
                expected = case["output"].encode("utf-8")
                if len(given) > _MAX_INPUT or len(expected) > max_output:
                    raise ValueError("Case exceeds the Docker judge's input or output limit")
                status, output = _run_case(
                    self.image, self.timeout, source, given, max_output=max_output
                )
                if status == "completed":
                    actual_words = output.lower() if fold else output
                    expected_words = expected.lower() if fold else expected
                    if actual_words.split() == expected_words.split():
                        continue
                    status = "wrong_answer"
                feedback = ""
                if group == "public":
                    feedback = f"{status}\nInput: {_excerpt(case['input'])}"
                    if status == "wrong_answer":
                        actual = output.decode("utf-8", errors="replace")
                        feedback += (
                            f"\nExpected: {_excerpt(case['output'])}\nGot: {_excerpt(actual)}"
                        )
                return {"status": status, "public_ok": group == "hidden", "feedback": feedback}
        return {"status": "pass", "public_ok": True, "feedback": ""}
