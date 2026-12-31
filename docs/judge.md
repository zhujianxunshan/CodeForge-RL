# Running Python test cases with Docker

The judge runs each input in a fresh Linux container. It expects a POSIX host, the Docker CLI, access to a Docker engine that enforces resource limits, and a trusted Python image already present on that engine. An unavailable runtime or failed container launch aborts judging. There is no local execution fallback or implicit image download.

## Try a single task

Install the project and pull the image on the designated judge machine.

```bash
docker pull python:3.12-alpine
CODEFORGE_DOCKER_TESTS=1 python -m unittest discover -s tests -p test_judge.py -v
```

Use a trusted image pinned by digest for repeatable runs. The default tag can change.

```python
from codeforge.judge import DockerJudge

task = {
    "id": "double",
    "split": "train",
    "problem": "Read an integer and print twice its value.",
    "public": [{"input": "2\n", "output": "4\n"}],
    "hidden": [{"input": "7\n", "output": "14\n"}],
}
judge = DockerJudge(image="python:3.12-alpine", timeout=3.0)
print(judge(task, "print(4)"))
# {'status': 'wrong_answer', 'public_ok': True, 'feedback': ''}
print(judge(task, "print(2 * int(input()))"))
# {'status': 'pass', 'public_ok': True, 'feedback': ''}
```

## Scoring

The judge checks public examples in order, then additional cases in order. It stops at the first failure. At least one public case is required. A program receives only its own source and the current input. Expected outputs stay on the host. The host compares UTF-8 bytes token by token, ignoring runs of ASCII whitespace. Floating point tolerance, interactive problems and multiple valid outputs require a different checker.

A public failure includes its status and input. A wrong answer also includes expected and actual output. Each excerpt is truncated to 512 characters and JSON-escaped. The judge discards stderr. A hidden failure returns its status with `public_ok=True` and empty feedback. Only public failures should trigger a retry. A pass certifies the available tests only.

| Status | Meaning |
| --- | --- |
| `pass` | Every case passed |
| `wrong_answer` | The program exited normally and output differed |
| `runtime_error` | Empty or oversized code, nonzero exit, or a memory kill |
| `timeout` | The per-case wall clock budget expired |
| `output_limit` | Combined stdout and stderr exceeded 64 KiB |

The clock starts when the interpreter announces readiness and includes transferring source and input. Container startup has a separate 30-second limit. Source is limited to 128 KiB, case input to 1 MiB, and expected output to 64 KiB. Invalid case sizes raise an exception. This design favors simple isolation over throughput. Each test case incurs its own Docker startup cost.

## Operating boundaries

- Containers use UID and GID 65534, a read-only root, 16 MiB of temporary space at `/tmp`, no host mounts, no network access beyond loopback, dropped capabilities and no privilege escalation. Resource limits include one CPU, 256 MiB of memory, 32 processes and 64 open files per process.
- Use a dedicated disposable judge host or VM without credentials or sensitive workloads for untrusted submissions. Keep the Docker daemon and kernel patched. Docker containers share a kernel. The engine control socket is highly privileged and must stay outside submitted programs. For public multi-tenant workloads, use a hardened external execution service.
- Do not place secrets in problem data or the image. Treat program output and feedback as untrusted text. Keep evaluation cases separate from training. Repeated access to verdicts can reveal information even when hidden feedback is blank.
- The client removes its own uniquely named container after each case, including timeouts and output overflows. After an abrupt host shutdown or lost daemon connection, inspect `docker ps -a --filter name=codeforge-` on the judge machine. Check ownership and run state before removing a leftover container.
