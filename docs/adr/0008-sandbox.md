# 0008 Sandbox for model-written code

Date: 2026-12-09
Status: accepted

## Context

Milestone M9 lets the language model write code: custom signals and one-off analyses. That code is untrusted (D10): it may be wrong, wasteful, or hostile if the model was steered by something it read. The design (`docs/06-agent.md`) asks for a container per execution with no network, a read-only root, a scratch directory, a non-root user, resource limits and no secrets; data only through a point-in-time client; and a weaker fallback that the user must opt into.

Facts about the build machine (macOS, Darwin 25.6, checked 2026-12-09):

- Docker 29.10 is installed but the daemon was not running (`docker info`: "failed to connect to the docker API at unix:///Users/.../.docker/run/docker.sock ... no such file or directory"). The container level could therefore be written but **not executed or verified here**.
- macOS refuses `setrlimit` for `RLIMIT_AS`, `RLIMIT_DATA` and `RLIMIT_RSS` ("current limit exceeds maximum limit"); `RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE` and `RLIMIT_NPROC` work.
- numpy imports `ctypes` itself, so `ctypes` is always loaded in a process that has numpy.

Scope of this decision: the sandbox runner, the wire protocol, the point-in-time client, the static pre-check, the conformance suite, the registry of custom signals, and three tools. **Out of scope for this pass:** custom forecasting models (`register_custom_model`), the neural model tier, the local language-model runtime manager, figures returned from analysis code, and the per-day sandbox CPU budget.

## Decision

Model-written code never runs in the main process. It runs in a child process at one of two isolation levels, talks to the host only over its stdin/stdout pipes, and reads market data only by asking the host, which answers from a `PITView` bound to a decision time the host chose.

### Isolation levels

1. **`container`** (the security boundary). `docker run --rm -i --network none --read-only --tmpfs /scratch:rw,noexec,nosuid,nodev,size=64m --workdir /scratch --user 65534:65534 --cap-drop ALL --security-opt no-new-privileges --cpus N --memory M --memory-swap M --pids-limit P --ulimit fsize=... --ulimit core=0`, from `src/quantlab/sandbox/image/Dockerfile` (slim Python, numpy pinned to the host's version, the single-file client; pip removed). No volume is mounted and no host environment variable is passed. The host kills the container on a wall-time limit.
2. **`reduced`** (fallback, opt-in). A subprocess of the same interpreter started with `-P -s -S -B`, an environment consisting only of five fixed non-secret variables (`PYTHONHASHSEED=0` and thread-count caps), a fresh scratch directory as working directory (deleted afterwards), its own session, and `setrlimit` for CPU seconds, file size, open files, core size and number of processes (zero new processes), plus address space where the OS allows it. Inside the child: a builtins table without `open`/`exec`/`eval`/`compile`/`__import__`, an import allow-list (numpy, math, statistics, the client), and an audit hook that refuses file access outside scratch, sockets, process creation, `ctypes` calls, directory listing and loading modules from outside the standard library and site directory. On systems that do not honour a memory rlimit (macOS) a watchdog thread in the child kills it when its resident set passes the limit.

   `-P -s -S` is used instead of `-I -S` because `-I` implies `-E`, which would ignore `PYTHONHASHSEED`; a fixed hash seed is needed for reproducible runs, and since the environment is constructed from scratch nothing else can enter through it.

A usable container always wins. The reduced level runs only when `QUANTLAB_SANDBOX_ALLOW_REDUCED=true` (default false); otherwise every entry point raises `SandboxUnavailable` with the setting to change and the reason the level is weaker. `sandbox_status()` reports the level in effect (`container`, `reduced` or `unavailable`). The same in-process guards and rlimits are also active inside the container, as defence in depth.

### Threat model

| Threat | `container` (designed; not verified on the build machine) | `reduced` (verified on macOS) |
|---|---|---|
| Network access | Stopped by the kernel: no network namespace interfaces. | Stopped only in Python: `socket`, `ssl`, `urllib`, `http`, `asyncio` cannot be imported and socket audit events are refused. **Native code would not be stopped.** |
| Reading host files (keys, `.env`, data store) | Stopped: nothing is mounted; root is read-only. | Stopped only in Python: the audit hook refuses `open`/`os.open`/listing outside scratch, the standard library and site-packages. `os.stat` is not audited, so file existence can be probed. |
| Writing host files | Stopped: read-only root, `noexec` tmpfs scratch. | Audit hook allows writes only under scratch; file size capped by `RLIMIT_FSIZE`. |
| Spawning processes | `--pids-limit`, no shell tools beyond the base image, no privileges. | `RLIMIT_NPROC=0` (kernel) and refused audit events. |
| Reading secrets from the environment | Stopped: no host variable is passed. | Stopped: the child's environment is built from scratch (tested with a planted secret). |
| CPU exhaustion | `--cpus`, `RLIMIT_CPU`, host wall-time kill. | `RLIMIT_CPU` (kernel), host wall-time kill. |
| Memory exhaustion | cgroup limit (kernel). | Linux: `RLIMIT_AS`. macOS: watchdog thread, best effort; one huge allocation inside a single C call can overshoot until the call returns or the wall time expires. |
| Flooding the host with output | Frames above the limit are refused before they are read; text is truncated in the child; tables are size-checked twice. | Same. |
| Look-ahead or holdout access through the data client | Not possible by construction: see below. | Same (host-side, independent of level). |
| Escaping the Python guards (introspection to recover real builtins, `ctypes`, a crafted extension module) | Contained by the container. | **Not reliably stopped.** The audit hook refuses `ctypes` use and imports from scratch, but in-process Python restrictions are not a security boundary. A determined attacker who gets native code execution has the user's full privileges. |
| Kernel or container-runtime vulnerabilities, side channels | Not addressed. | Not addressed. |

The honest summary: the reduced level protects against mistakes and against casual misuse, and it makes violations loud. It does not protect against a determined adversary. That is why it needs an explicit opt-in.

### Static pre-check

Before execution an AST pass rejects imports outside the allow-list, `open`, `exec`/`eval`/`compile`/`__import__`, references to `os`/`sys`/`subprocess`/`socket`/`ctypes`/`importlib`, all dunder attribute access, `getattr` with a non-literal or private name, string literals naming dunders, `global`/`nonlocal`, async code, metaclasses, and numpy's file and FFI entry points. It exists for clear error messages and defence in depth. **It is not the security boundary; the container is.** The isolation tests bypass it on purpose.

### Data: the point-in-time client

- The host keeps the `Panel`. The child receives code, limits, and per request: the decision index, its clock, instrument names and `periods_per_year`.
- Wire format: length-prefixed JSON frames on the child's stdin/stdout (pipes work with `--network none`; no socket is used, a deviation from "local socket" in `06-agent.md`). Arrays are base64 of little-endian float64 with a shape.
- For a custom signal the host sends one "compute scores for this decision" request per rebalance. The child's `View` object has the read methods of `PITView` (`window`, `latest`, `returns`, `prices`, `members`, `has_field`, `index`, `clock`, `instruments`, `periods_per_year`); each read is a request `{op, name, lookback}` that the host serves from the same `PITView` the engine passed in. Clock, scope and lockbox were enforced when the panel was loaded, exactly as for built-in signals.
- A request has no field for a decision time, dataset, snapshot or scope. Extra fields and unknown operations are refused (not ignored, so attempts are visible). Everything from the child is validated as untrusted input.
- The child never receives the panel, a file path, or a secret.

### Custom signals

- Interface `signal/v1`: `signal(view, params) -> float64 array [N]` (NaN = no opinion), optional `DEFAULTS`, `FEATURES`, and `lookback(params)` or `LOOKBACK`.
- Registration runs the conformance suite in the sandbox on synthetic data: contract at every decision including the first bars, not NaN-only, determinism across two fresh processes started in different wall-clock seconds, the perturbation test for look-ahead, and a runtime budget. No real data is touched, so no trial is spent.
- Because the client cannot serve a future row, a signal cannot look ahead by indexing; such a bug raises. The perturbation test therefore guards the chain (serving, client, candidate) and catches future information arriving by another route, for example a feature stamped as known too early. The tests show both, and show that a future-encoding feature with an honest knowledge time is worthless through the client.
- Code is stored by content hash (SHA-256 of the interface and the normalised source) in table `custom_signal`, with the conformance report and the isolation level it ran at. Rows are never deleted or updated. A signal that failed is on record and cannot be opened; registering the same code again returns the same failed record.
- Engines use `custom_signal_def(code_hash, session)`, a `SignalDef` whose function is a proxy (`SandboxedSignal`) to a live sandbox session. No glue imports custom code into the main process. A spec names the signal `custom:<hash>`, so the code is part of the spec hash and of the trial count.

### Ad hoc analysis

`sandbox_run_analysis` runs free-form code with `view` (bound to the last decision of an exploration-scope panel), `np` and `table(...)`, and returns small tables and truncated text. Every execution writes a ledger row of kind `adhoc` in family `adhoc` before any data is loaded, and closes it as finished or failed; a period reaching the holdout is refused by the lockbox and that attempt is recorded too. Synthetic datasets are recorded with `synthetic=1` and counted separately (ADR 0003). Code rejected by the pre-check, and calls refused for lack of an isolation level, run nothing and see nothing, so they are not trials.

## Alternatives considered

- **In-process restricted execution (RestrictedPython-style) only.** Rejected: not a boundary, and it would run untrusted code in the process that holds the lockbox token types and the metadata database.
- **A local socket for the data client**, as the design doc says. Rejected for now: pipes need no network namespace, no port, no file in scratch, and work unchanged with `--network none`.
- **Shipping the panel (or Parquet files) into the sandbox.** Rejected: look-ahead and the lockbox would then be enforced by the untrusted side.
- **`sandbox-exec` (Seatbelt) for the reduced level on macOS.** Would give a kernel-level network and file block, but the tool is deprecated, undocumented, and cannot be nested inside another Seatbelt sandbox (the situation of this build). Worth revisiting.
- **Making the reduced level the silent default when Docker is missing.** Rejected: the user must know which guarantee they have.
- **Re-running conformance when a failed hash is registered again.** Rejected: it would let a flaky or nondeterministic signal be retried until it passes.

## Consequences

- Custom signals cost one pipe round trip per data read per rebalance; fine for daily research, and the price of keeping the clock on the host.
- The conformance suite tests default parameters on a small complete panel without universe fields. A signal that depends only on the calendar date of the wall clock would pass the determinism check. The trial ledger and the engine's own timing rules still apply to every real run.
- **Open items before M9 can be accepted:** build the image and run `tests/sandbox` with a running container daemon (the roadmap requires all sandbox tests to pass at the container level); pin the base image by digest after the first pull; wire `custom:<hash>` into signal resolution and the tools into the main registry; show `sandbox_status()` in the `status` tool.
- Revisit if: a Linux deployment appears (add seccomp and a user namespace to the reduced level, or drop it), custom models are added (same protocol, a `fit`/`predict` interface), or analysis needs figures (return image bytes, never executable content).

## Addendum, 2026-12-09: container level verified

With the Docker daemon running (Docker Desktop 29.10.1, Apple Silicon), the image builds and all 135 tests in `tests/sandbox` pass at both levels, including the 30 container-level tests that had never run. Two defects appeared on the first container run and were fixed:

- **Address-space limit.** The child set `RLIMIT_AS` to the memory limit. On Linux that caps virtual address space, several times the resident memory of an interpreter with numpy loaded, so imports failed ("failed to map segment") and outputs hit a spurious memory error. At the container level the child now sets no address-space limit; the container's memory cgroup is the limit, and the resident-memory watchdog supplies the clear message.
- **PID 1 ignores the CPU-limit signal.** The sandboxed process was PID 1 in its container, where signals with a default action are ignored, so a CPU-bound loop died at the hard limit by SIGKILL and was reported as a memory kill. `docker run` now uses `--init`.

Still unverified: the reduced level on Linux (its `RLIMIT_AS` path has the same address-space problem in principle and should get headroom before anyone relies on it), the image base tag is not pinned by digest, and no adversarial review of the container configuration has been done beyond these tests.

## Addendum, 2026-12-10: custom forecasting models, forward-only time, stale images

**Custom forecasting models** (interface `model/v1`) use the same child, protocol and point-in-time client as signals. The code defines `fit(view, spec, seed) -> state` and `predict(view, state) -> float64[N]`, optionally `TARGETS`, `DEFAULTS` and `MIN_HISTORY` / `min_history(spec)`. Decisions:

- **Fitted state never crosses the pipe.** It stays in the child under a handle the host chose; the host keeps the handle and a SHA-256 digest of a canonical encoding of the state. The child refuses a state that is not plain data (numbers, strings, numeric arrays, lists, dicts). The host never unpickles or interprets anything built by untrusted code, and a handle from one session is refused by another.
- **Conformance runs the real walk-forward driver** on a synthetic panel for every declared target (`sandbox/model_conformance.py`). Checks: static, loads, executes, output contract, not all NaN, deterministic (fresh process, later wall-clock second), no look-ahead (perturbation with refits on both sides of the cut), runtime budget (`QUANTLAB_SANDBOX_MODEL_CONFORMANCE_BUDGET_SECONDS`, 90 s by default). A model that ignores the data passes with a warning.
- **Storage** is a separate append-only table, `custom_model`, hashed with the interface tag, so a signal and a model with the same text never resolve to each other.
- **Use in runs**: `tools/custom.py` opens one session per referenced model for the length of a run and installs a factory through `models.registry.use_models`. The model registry never imports sandbox code. Custom models cannot be tuned with a `search`; their hyperparameters are checked against `DEFAULTS`.
- `quantlab model register / list` and the tools `model_register_custom` / `model_list_custom`.

**Forward-only time per child (applies to signals, models and analysis).** Custom code may keep module-level state between calls. A child that has served decision time *t2* could therefore answer a later request for *t1 < t2* with data it cached after *t1*. That happens whenever a session makes a second pass over the same period: two configurations of one custom model in a spec, a robustness re-run, a parameter-neighbourhood variant of a custom signal. The conformance suite cannot see this, because each of its passes is honest. `SandboxSession.request` now replaces the child with a fresh process whenever a request's decision time is earlier than the last one served. The new child must declare exactly what the old one did. Tests show a caching signal and a caching model gaining nothing from a second pass, at both levels. This closed a gap that had existed for custom signals since M9.

**Stale images.** The child client is baked into the image under a fixed tag, so an image built from an older client would silently run an old protocol. The build now labels the image with the SHA-256 of `child_client.py`, and the probe reports a mismatched image as unavailable with the rebuild command.

The parked branch's other hardening was taken with it and verified at both levels:
- The wall clock is refused statically (`.now()`, `today`, `utcnow`, `datetime64`, the strings "now" and "today"), and `view.clock.now` disables its own wall-clock constructors.
- The conformance panel carries a point-in-time universe, and `view.universes()` is available.
- A signal that ignores the data gets a warning.
- The reduced level on Linux plans `RLIMIT_DATA` with headroom instead of `RLIMIT_AS`. This is still unverified on Linux.

A wall-clock read built from a string at run time still passes the static check and is caught by the determinism check; a test keeps such a candidate.

Verified 2026-12-10 with Docker 29.10.1: `tests/sandbox`, 170 passed, none skipped, at both levels. The image was rebuilt from the new client. One isolation test was flaky under load (a 1 s CPU limit in the test helper killed a child during start-up); the helper now allows 3 s.
