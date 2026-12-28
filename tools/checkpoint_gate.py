#!/usr/bin/env python3
"""On-demand build-boundary checkpoint gate for UnbiasedHalo.

Zero daemons, stdlib Python 3 only, fail-closed, deterministic JSON manifests.

Modes:
  --mode cpu          Verify clean git tree + submodule pins, run capped
                      node3 build command (optional) and auto-detected/custom
                      gates, emit immutable manifest.json, and create local
                      annotated git tag ckpt/<YYYYMMDD>-<slug>-<sha8> ONLY
                      when every gate passes.
  --mode gpu-boundary Atomic backup + candidate swap + fatbin spill check +
                      T=0 canary parity/telemetry gate against prior checkpoint.
                      Applies ctmar 2026-12-28 low-improvement-floor policy
                      (NO 5% floor; default --min-gain-pct 0.5). On ANY RED
                      gate, automatically restores <binary>.ckpt-bak, verifies
                      restored sha256, records rolled_back=true, refuses to
                      tag, and exits non-zero.
  --verify-manifest   Re-check self-integrity digest, recorded binary sha256s,
                      and annotated git tag of an existing manifest.json.
  --selftest          Run a self-contained temp-repo smoke test (never touches
                      the caller's repo, tags, or bench/checkpoints/).

Exit codes:
  0  PASS (all gates passed / manifest verified / selftest passed)
  1  FAIL / RED gate verdict (dirty tree, gate failure, spill, canary mismatch,
     residency floor miss, perf regression, manifest integrity mismatch)
  2  SETUP / USAGE error (missing files, invalid JSON, unsafe build args,
     tag collision, existing immutable manifest)
  3  ROLLBACK FAILURE (post-swap RED gate whose automatic restore failed or
     whose restored sha256 did not match pre-swap backup)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import re
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any

SCHEMA_VERSION = 1
POLICY_NAME = "ctmar-2026-12-28-perf-gate-roi"
DEFAULT_MIN_GAIN_PCT = 0.5
DEFAULT_MAX_REGRESSION_PCT = 1.0
DEFAULT_BACKUP_SUFFIX = ".ckpt-bak"
DEFAULT_TAG_PREFIX = "ckpt"
DEFAULT_MAX_JOBS = 4
DEFAULT_MEMORY_MAX = "16G"
NODE3_MAX_MEMORY_BYTES = 16 * 1024**3
DEFAULT_NICE = 19
DEFAULT_FATBIN_REGEX = ".*"
BANNED_BUILD_HOSTS = frozenset({"node1", "node2"})
TAIL_LIMIT = 4000
CANARY_REQUIRED_KEYS = ("canary_sha256", "a_eff", "ms_per_step", "residency_pct", "tps")
HEX_SHA_RE = re.compile(r"[0-9a-fA-F]{8,128}")
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,47}$")
SHELL_SEPARATORS = frozenset({";", "&&", "||", "|", "&", "\n"})
MEMORY_RE = re.compile(r"^\s*(\d+)\s*([kmgt]?i?b?)?\s*$", re.IGNORECASE)
UNTRACKED_MANIFEST_RE = re.compile(r"^bench/checkpoints/\d{8}T\d{6}Z-[0-9a-f]{8}(?:-\d{2})?/manifest\.json$")


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def short_host() -> str:
    return socket.gethostname().split(".")[0].strip() or "unknown"


def tail(text: str | None, limit: int = TAIL_LIMIT) -> str:
    if not text:
        return ""
    if len(text) <= limit:
        return text
    return "...[truncated]...\n" + text[-limit:]


def sha256_file(path: pathlib.Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-RFC8259 JSON constant rejected: {token!r}")


def loads_strict_json(text: str) -> Any:
    """Parse JSON strictly, rejecting NaN, Infinity, and -Infinity."""
    return json.loads(text, parse_constant=_reject_json_constant)


def as_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"field {name!r} must be a finite number, got {val!r}")
    try:
        f = float(val)
    except OverflowError as exc:
        raise ValueError(f"field {name!r} overflows float: {val!r}") from exc
    if not math.isfinite(f):
        raise ValueError(f"field {name!r} must be finite, got {val!r}")
    return f


def canonical_json_bytes(obj: dict[str, Any]) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def compute_manifest_digest(manifest: dict[str, Any]) -> str:
    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def run_cmd(
    cmd: list[str] | str,
    *,
    cwd: pathlib.Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 600,
    shell: bool = False,
) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            shell=shell,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr, round(time.monotonic() - t0, 4)
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout.decode("utf-8", "replace") if exc.stdout else "")
        err = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr.decode("utf-8", "replace") if exc.stderr else "")
        return 124, out, err + f"\nTIMEOUT after {timeout}s", round(time.monotonic() - t0, 4)
    except FileNotFoundError as exc:
        return 127, "", f"command not found: {exc}", round(time.monotonic() - t0, 4)
    except OSError as exc:
        return 126, "", f"exec error: {exc}", round(time.monotonic() - t0, 4)


def sanitize_slug(raw: str) -> str:
    slug = raw.strip().lower().replace(" ", "-").replace("/", "-")
    slug = re.sub(r"[^a-z0-9._-]+", "-", slug).strip("-.")
    if not slug or not SLUG_RE.match(slug):
        raise ValueError(f"invalid slug {raw!r}; use lowercase alphanumeric, '-', '_', '.'")
    return slug


def git_run(repo: pathlib.Path, args: list[str], timeout: int = 60) -> tuple[int, str, str]:
    rc, out, err, _ = run_cmd(["git", "-C", str(repo), *args], timeout=timeout)
    return rc, out, err


def inspect_git_state(repo: pathlib.Path) -> dict[str, Any]:
    rc, head_out, head_err = git_run(repo, ["rev-parse", "--verify", "HEAD"])
    if rc != 0:
        raise RuntimeError(f"not a valid git repository with HEAD at {repo}: {head_err.strip()}")
    super_sha = head_out.strip().lower()
    if len(super_sha) != 40:
        raise RuntimeError(f"unexpected HEAD sha: {super_sha!r}")

    _, branch_out, _ = git_run(repo, ["rev-parse", "--abbrev-ref", "HEAD"])
    branch = branch_out.strip() or "HEAD"

    rc_st, st_out, st_err = git_run(repo, ["status", "--porcelain=v1", "--untracked-files=all"])
    if rc_st != 0:
        raise RuntimeError(f"git status failed: {st_err.strip()}")
    dirty_entries: list[str] = []
    ignored_manifests: list[str] = []
    for line in st_out.splitlines():
        if not line.strip():
            continue
        if line.startswith("?? ") and UNTRACKED_MANIFEST_RE.match(line[3:].strip()):
            ignored_manifests.append(line[3:].strip())
            continue
        dirty_entries.append(line)

    submodules: dict[str, dict[str, str]] = {}
    submodules_clean = True
    rc_sm, sm_out, sm_err = git_run(repo, ["submodule", "status"])
    if rc_sm != 0:
        raise RuntimeError(f"git submodule status failed: {sm_err.strip()}")
    for line in sm_out.splitlines():
        if not line.strip():
            continue
        prefix = line[0]
        rest = line[1:].strip().split()
        if len(rest) < 2:
            continue
        sm_sha, sm_path = rest[0], rest[1]
        if prefix == "-":
            status = "uninitialized"
            submodules_clean = False
        elif prefix == "+":
            status = "mismatch"
            submodules_clean = False
        elif prefix == "U":
            status = "conflict"
            submodules_clean = False
        else:
            status = "clean"
            sub_dir = repo / sm_path
            if sub_dir.is_dir():
                rc_sub, sub_out, _ = git_run(sub_dir, ["status", "--porcelain=v1", "--untracked-files=normal"])
                if rc_sub != 0 or sub_out.strip():
                    status = "dirty"
                    submodules_clean = False
        submodules[sm_path] = {"sha": sm_sha.lower(), "status": status}

    return {
        "repo_root": str(repo),
        "super_sha": super_sha,
        "sha8": super_sha[:8],
        "branch": branch,
        "dirty_entries": dirty_entries,
        "ignored_untracked_manifests": ignored_manifests,
        "submodules": submodules,
        "worktree_clean": len(dirty_entries) == 0,
        "submodules_clean": submodules_clean,
    }


def tag_exists(repo: pathlib.Path, tag: str) -> bool:
    rc, _, _ = git_run(repo, ["rev-parse", "--verify", "--quiet", f"refs/tags/{tag}"])
    return rc == 0


def create_annotated_tag(repo: pathlib.Path, tag: str, commit_sha: str, message: str) -> None:
    rc, _, err = git_run(repo, ["tag", "-a", tag, "-m", message, commit_sha])
    if rc != 0:
        raise RuntimeError(f"git tag failed for {tag}: {err.strip()}")


def delete_tag(repo: pathlib.Path, tag: str) -> None:
    git_run(repo, ["tag", "-d", tag])


def parse_memory_bytes(spec: str) -> int:
    """Parse a systemd-style MemoryMax specification (base-1024 K/M/G/T) to bytes."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError(f"invalid --memory-max value: {spec!r}")
    raw = spec.strip()
    if raw.lower() in ("infinity", "max", "none"):
        raise ValueError(f"unbounded --memory-max value rejected: {spec!r}")
    m = MEMORY_RE.match(raw)
    if not m:
        raise ValueError(f"invalid --memory-max format: {spec!r}")
    amount = int(m.group(1))
    unit = (m.group(2) or "").lower()
    if amount <= 0:
        raise ValueError(f"--memory-max must be positive, got {spec!r}")
    mult_map = {
        "": 1,
        "b": 1,
        "k": 1024,
        "kb": 1024,
        "kib": 1024,
        "m": 1024**2,
        "mb": 1024**2,
        "mib": 1024**2,
        "g": 1024**3,
        "gb": 1024**3,
        "gib": 1024**3,
        "t": 1024**4,
        "tb": 1024**4,
        "tib": 1024**4,
    }
    if unit not in mult_map:
        raise ValueError(f"unsupported --memory-max unit {unit!r} in {spec!r}")
    return amount * mult_map[unit]


def _validate_job_count(raw_val: str, max_jobs: int, source: str) -> int:
    if not raw_val or not raw_val.isdigit():
        raise ValueError(f"{source} uses unbounded or non-numeric job count {raw_val!r}; cap at -j{max_jobs}")
    jobs = int(raw_val)
    if jobs <= 0:
        raise ValueError(f"{source} job count must be >= 1, got {jobs}")
    if jobs > max_jobs:
        raise ValueError(f"{source} requests {jobs} jobs, exceeding cap -j{max_jobs}")
    return jobs


def _check_jobs_in_flag_str(flags: str, max_jobs: int, source: str) -> bool:
    """Validate any -j/--jobs/--parallel flags in a flags string (e.g. MAKEFLAGS).

    Returns True if an explicit valid job cap <= max_jobs was found.
    """
    try:
        tokens = shlex.split(flags, posix=True)
    except ValueError as exc:
        raise ValueError(f"cannot parse {source}={flags!r}: {exc}") from exc
    found_cap = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("-j", "--jobs", "--parallel"):
            if i + 1 >= len(tokens) or not tokens[i + 1].isdigit():
                raise ValueError(f"{source}={flags!r} uses unbounded {tok}; cap at -j{max_jobs}")
            _validate_job_count(tokens[i + 1], max_jobs, f"{source} {tok}")
            found_cap = True
            i += 2
            continue
        if tok.startswith("-j") and len(tok) > 2:
            _validate_job_count(tok[2:], max_jobs, f"{source} -j")
            found_cap = True
        elif tok.startswith("--jobs="):
            _validate_job_count(tok.split("=", 1)[1], max_jobs, f"{source} --jobs")
            found_cap = True
        elif tok.startswith("--parallel="):
            _validate_job_count(tok.split("=", 1)[1], max_jobs, f"{source} --parallel")
            found_cap = True
        i += 1
    return found_cap


def _split_shell_segments(build_cmd: str) -> list[list[str]]:
    lexer = shlex.shlex(build_cmd, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    tokens = list(lexer)
    segments: list[list[str]] = []
    cur: list[str] = []
    for tok in tokens:
        if tok in SHELL_SEPARATORS or "\n" in tok:
            if cur:
                segments.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        segments.append(cur)
    return segments


def _check_build_segment(
    seg: list[str],
    max_jobs: int,
    *,
    env_makeflags_cap: bool,
    env_cmake_cap: bool,
    require_explicit_jobs: bool,
) -> tuple[bool, bool]:
    """Validate one shell segment of a build command.

    Returns (updated_makeflags_cap, updated_cmake_cap).
    """
    makeflags_cap = env_makeflags_cap
    cmake_cap = env_cmake_cap
    if not seg:
        return makeflags_cap, cmake_cap

    idx = 0
    # Handle leading env assignments and `env` / `export`
    while idx < len(seg):
        tok = seg[idx]
        if tok == "env":
            idx += 1
            continue
        if tok == "export":
            for arg in seg[idx + 1 :]:
                if "=" in arg:
                    k, v = arg.split("=", 1)
                    if k == "CMAKE_BUILD_PARALLEL_LEVEL":
                        _validate_job_count(v, max_jobs, "CMAKE_BUILD_PARALLEL_LEVEL")
                        cmake_cap = True
                    elif k == "MAKEFLAGS":
                        if _check_jobs_in_flag_str(v, max_jobs, "MAKEFLAGS"):
                            makeflags_cap = True
            return makeflags_cap, cmake_cap
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tok):
            k, v = tok.split("=", 1)
            if k == "CMAKE_BUILD_PARALLEL_LEVEL":
                _validate_job_count(v, max_jobs, "CMAKE_BUILD_PARALLEL_LEVEL")
                cmake_cap = True
            elif k == "MAKEFLAGS":
                if _check_jobs_in_flag_str(v, max_jobs, "MAKEFLAGS"):
                    makeflags_cap = True
            idx += 1
            continue
        break

    if idx >= len(seg):
        return makeflags_cap, cmake_cap

    cmd_tok = seg[idx]
    cmd_base = os.path.basename(cmd_tok)
    args = seg[idx + 1 :]

    # Recurse into shell wrapper invocations (e.g. bash -c "make -j8")
    if cmd_base in ("bash", "sh", "zsh") and len(args) >= 2:
        for ai, atok in enumerate(args):
            if atok in ("-c", "-lc", "-cl") and ai + 1 < len(args):
                _check_build_cmd_tokens(
                    args[ai + 1],
                    max_jobs,
                    env_makeflags_cap=makeflags_cap,
                    env_cmake_cap=cmake_cap,
                    require_explicit_jobs=require_explicit_jobs,
                )
                return makeflags_cap, cmake_cap

    # Also skip harmless wrapper prefixes like nice / ionice / time / command
    if cmd_base in ("nice", "ionice", "time", "command"):
        sub_idx = 0
        while sub_idx < len(args):
            atok = args[sub_idx]
            if atok in ("-n", "-c"):
                sub_idx += 2
                continue
            if atok.startswith("-"):
                sub_idx += 1
                continue
            break
        if sub_idx < len(args):
            return _check_build_segment(
                args[sub_idx:],
                max_jobs,
                env_makeflags_cap=makeflags_cap,
                env_cmake_cap=cmake_cap,
                require_explicit_jobs=require_explicit_jobs,
            )
        return makeflags_cap, cmake_cap

    found_job_cap = False
    is_cmake_build = cmd_base == "cmake" and "--build" in args
    is_make_or_ninja = cmd_base in ("make", "gmake", "ninja")

    i = 0
    while i < len(args):
        tok = args[i]
        if tok in ("-j", "--jobs", "--parallel"):
            if i + 1 >= len(args) or not args[i + 1].isdigit():
                raise ValueError(
                    f"build command uses unbounded {tok} flag; cap at -j{max_jobs}: {' '.join(seg)}"
                )
            _validate_job_count(args[i + 1], max_jobs, f"build command {tok}")
            found_job_cap = True
            i += 2
            continue
        if tok.startswith("-j") and len(tok) > 2:
            _validate_job_count(tok[2:], max_jobs, "build command -j")
            found_job_cap = True
        elif tok.startswith("--jobs="):
            _validate_job_count(tok.split("=", 1)[1], max_jobs, "build command --jobs")
            found_job_cap = True
        elif tok.startswith("--parallel="):
            _validate_job_count(tok.split("=", 1)[1], max_jobs, "build command --parallel")
            found_job_cap = True
        i += 1

    if require_explicit_jobs and not found_job_cap:
        if cmd_base == "ninja":
            raise ValueError(
                f"build command runs bare {cmd_base} without explicit -j<={max_jobs}: {' '.join(seg)}"
            )
        if cmd_base in ("make", "gmake") and not makeflags_cap:
            raise ValueError(
                f"build command runs {cmd_base} without explicit -j<={max_jobs} (or capped MAKEFLAGS): {' '.join(seg)}"
            )
        if is_cmake_build and not cmake_cap:
            raise ValueError(
                f"build command runs 'cmake --build' without explicit -j/--parallel <={max_jobs} "
                f"(or capped CMAKE_BUILD_PARALLEL_LEVEL): {' '.join(seg)}"
            )
    return makeflags_cap, cmake_cap


def _check_build_cmd_tokens(
    build_cmd: str,
    max_jobs: int,
    *,
    env_makeflags_cap: bool,
    env_cmake_cap: bool,
    require_explicit_jobs: bool,
) -> None:
    try:
        segments = _split_shell_segments(build_cmd)
    except ValueError as exc:
        raise ValueError(f"cannot parse build command {build_cmd!r}: {exc}") from exc
    makeflags_cap = env_makeflags_cap
    cmake_cap = env_cmake_cap
    for seg in segments:
        makeflags_cap, cmake_cap = _check_build_segment(
            seg,
            max_jobs,
            env_makeflags_cap=makeflags_cap,
            env_cmake_cap=cmake_cap,
            require_explicit_jobs=require_explicit_jobs,
        )


def check_build_jobs_cap(
    build_cmd: str,
    max_jobs: int,
    *,
    env: dict[str, str] | None = None,
    require_explicit_jobs: bool = True,
) -> None:
    """Fail closed if a build command asks for unlimited, missing, or >max_jobs parallelism."""
    if max_jobs <= 0:
        raise ValueError(f"max_jobs must be >= 1, got {max_jobs}")
    check_env = os.environ if env is None else env
    env_makeflags_cap = False
    makeflags = check_env.get("MAKEFLAGS", "")
    if makeflags:
        env_makeflags_cap = _check_jobs_in_flag_str(makeflags, max_jobs, "MAKEFLAGS")
    env_cmake_cap = False
    cmake_pl = check_env.get("CMAKE_BUILD_PARALLEL_LEVEL", "")
    if cmake_pl != "":
        _validate_job_count(cmake_pl.strip(), max_jobs, "CMAKE_BUILD_PARALLEL_LEVEL")
        env_cmake_cap = True
    _check_build_cmd_tokens(
        build_cmd,
        max_jobs,
        env_makeflags_cap=env_makeflags_cap,
        env_cmake_cap=env_cmake_cap,
        require_explicit_jobs=require_explicit_jobs,
    )


def systemd_user_scope_available() -> bool:
    if not shutil.which("systemd-run"):
        return False
    rc, _, _, _ = run_cmd(
        ["systemd-run", "--user", "--scope", "-p", "MemoryMax=16G", "nice", "-n", "19", "true"],
        timeout=15,
    )
    return rc == 0


def prepare_build_command(
    build_cmd: str,
    *,
    host: str,
    max_jobs: int,
    memory_max: str,
    nice_level: int,
    systemd_wrap: str,
    env: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    if host in BANNED_BUILD_HOSTS:
        raise RuntimeError(
            f"refusing to run --build-cmd on banned host {host!r}; builds run capped on node3 only"
        )
    if max_jobs <= 0:
        raise ValueError(f"--max-jobs must be >= 1, got {max_jobs}")
    mem_bytes = parse_memory_bytes(memory_max)
    if nice_level < -20 or nice_level > 19:
        raise ValueError(f"--nice must be in [-20, 19], got {nice_level}")

    if host == "node3":
        if max_jobs > DEFAULT_MAX_JOBS:
            raise ValueError(
                f"refusing --max-jobs {max_jobs} on node3; maximum allowed is {DEFAULT_MAX_JOBS}"
            )
        if mem_bytes > NODE3_MAX_MEMORY_BYTES:
            raise ValueError(
                f"refusing --memory-max {memory_max!r} on node3; maximum allowed is {DEFAULT_MEMORY_MAX}"
            )
        if nice_level < DEFAULT_NICE:
            raise ValueError(
                f"refusing --nice {nice_level} on node3; minimum allowed is {DEFAULT_NICE}"
            )

    check_build_jobs_cap(build_cmd, max_jobs, env=env, require_explicit_jobs=True)

    use_systemd = False
    if systemd_wrap == "on":
        use_systemd = True
    elif systemd_wrap == "off":
        if host == "node3":
            raise RuntimeError("refusing --systemd-wrap=off on node3; builds on node3 must run capped")
        use_systemd = False
    else:  # auto
        if host == "node3":
            if not systemd_user_scope_available():
                raise RuntimeError("systemd-run --user --scope unavailable on node3; cannot enforce build cap")
            use_systemd = True
        else:
            use_systemd = systemd_user_scope_available()

    if use_systemd:
        wrapped = [
            "systemd-run",
            "--user",
            "--scope",
            "-p",
            f"MemoryMax={memory_max}",
            "nice",
            "-n",
            str(nice_level),
            "bash",
            "-lc",
            build_cmd,
        ]
    else:
        wrapped = ["bash", "-lc", build_cmd]

    meta = {
        "enforced": True,
        "wrapped_systemd": use_systemd,
        "memory_max": memory_max if use_systemd else None,
        "nice": nice_level if use_systemd else None,
        "max_jobs": max_jobs,
    }
    return wrapped, meta


def find_fatbin_tool(repo: pathlib.Path, explicit: pathlib.Path | None) -> pathlib.Path | None:
    if explicit is not None:
        if not explicit.is_file():
            raise RuntimeError(f"--fatbin-tool not found: {explicit}")
        return explicit.resolve()
    for rel in ("tools/fatbin_triage.py", "tools/amd_audit/fatbin_triage.py"):
        cand = repo / rel
        if cand.is_file():
            return cand
    return None


def find_sibling_exec(binary: pathlib.Path | None, name: str) -> pathlib.Path | None:
    if binary is None:
        return None
    cand = binary.parent / name
    if cand.is_file() and os.access(cand, os.X_OK):
        return cand
    return None


def parse_gate_spec(raw: str, idx: int) -> tuple[str, str]:
    if "=" in raw:
        name, cmd = raw.split("=", 1)
        name = name.strip()
        cmd = cmd.strip()
        if name and re.match(r"^[A-Za-z0-9_.-]+$", name) and cmd:
            return name, cmd
    return f"gate_{idx}", raw.strip()


def write_immutable_manifest(manifest_dir: pathlib.Path, stem: str, manifest: dict[str, Any]) -> pathlib.Path:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    target_dir = manifest_dir / stem
    suffix = 0
    while target_dir.exists():
        suffix += 1
        target_dir = manifest_dir / f"{stem}-{suffix:02d}"
    target_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = target_dir / "manifest.json"

    final_doc = dict(manifest)
    final_doc["manifest_sha256"] = compute_manifest_digest(final_doc)
    encoded = (json.dumps(final_doc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")

    fd, tmp_name = tempfile.mkstemp(prefix=".manifest.", suffix=".tmp", dir=str(target_dir))
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o444)
        if manifest_path.exists():
            raise FileExistsError(f"refusing to overwrite existing immutable manifest: {manifest_path}")
        os.replace(tmp_path, manifest_path)
        dir_fd = os.open(str(target_dir), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return manifest_path


def atomic_copy_file(src: pathlib.Path, dst: pathlib.Path, *, mode: int | None = None) -> str:
    """Atomically replace dst with a verified copy of src, preserving mode."""
    expected_sha, _ = sha256_file(src)
    if mode is None:
        mode = stat.S_IMODE(dst.stat().st_mode) if dst.exists() else stat.S_IMODE(src.stat().st_mode)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.ckpt-", dir=str(dst.parent))
    tmp_path = pathlib.Path(tmp_name)
    try:
        with src.open("rb") as rf, os.fdopen(fd, "wb") as wf:
            shutil.copyfileobj(rf, wf, length=1 << 20)
            wf.flush()
            os.fsync(wf.fileno())
        os.chmod(tmp_path, mode)
        actual_sha, _ = sha256_file(tmp_path)
        if actual_sha != expected_sha:
            raise IOError(f"atomic copy digest mismatch for {dst}: {actual_sha} != {expected_sha}")
        os.replace(tmp_path, dst)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return expected_sha


def validate_backup_suffix(backup_suffix: str, binary_path: pathlib.Path, candidate_path: pathlib.Path) -> pathlib.Path:
    if not isinstance(backup_suffix, str) or not backup_suffix or not backup_suffix.strip():
        raise ValueError("--backup-suffix must be non-empty and non-whitespace")
    if backup_suffix != backup_suffix.strip():
        raise ValueError(f"--backup-suffix must not have leading/trailing whitespace: {backup_suffix!r}")
    if "/" in backup_suffix or "\\" in backup_suffix or "\x00" in backup_suffix or ".." in backup_suffix:
        raise ValueError(f"--backup-suffix must not contain path separators or '..': {backup_suffix!r}")
    backup_path = pathlib.Path(str(binary_path) + backup_suffix)
    if backup_path.resolve() == binary_path.resolve():
        raise ValueError(f"--backup-suffix {backup_suffix!r} resolves onto --binary {binary_path}")
    if backup_path.resolve() == candidate_path.resolve():
        raise ValueError(f"--backup-suffix {backup_suffix!r} resolves onto --candidate {candidate_path}")
    if backup_path.parent.resolve() != binary_path.parent.resolve():
        raise ValueError(f"--backup-suffix {backup_suffix!r} must keep backup in the same directory as --binary")
    return backup_path


def compute_tag_name(args: argparse.Namespace, git_state: dict[str, Any], now: dt.datetime) -> tuple[str, str]:
    slug = sanitize_slug(args.slug or ("cpu" if args.mode == "cpu" else "gpu"))
    prefix = (args.tag_prefix or "").strip()
    if not prefix or ".." in prefix or prefix.startswith("/") or prefix.endswith("/") or re.search(r"[\s~^:?*\[]", prefix):
        raise ValueError(f"invalid --tag-prefix: {args.tag_prefix!r}")
    tag_name = f"{prefix}/{now.strftime('%Y%m%d')}-{slug}-{git_state['sha8']}"
    return slug, tag_name


def make_policy_block(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "name": POLICY_NAME,
        "low_improvement_floor": True,
        "no_5pct_floor": True,
        "min_gain_pct": args.min_gain_pct,
        "max_regression_pct": args.max_regression_pct,
        "residency_floor_pct": args.residency_floor_pct,
        "max_jobs": args.max_jobs,
        "memory_max": args.memory_max,
        "nice": args.nice,
        "defer_technical_only": True,
        "high_roi_first": True,
    }


def make_gate_record(
    name: str,
    cmd: list[str] | str,
    rc: int | None,
    elapsed_s: float,
    status: str,
    *,
    reason: str | None = None,
    stdout: str = "",
    stderr: str = "",
) -> dict[str, Any]:
    return {
        "name": name,
        "cmd": cmd,
        "rc": rc,
        "elapsed_s": elapsed_s,
        "status": status,
        "reason": reason,
        "stdout_tail": tail(stdout),
        "stderr_tail": tail(stderr),
    }


def verify_manifest_file(manifest_path: pathlib.Path, *, repo_root: pathlib.Path | None = None) -> tuple[int, list[str]]:
    errors: list[str] = []
    if not manifest_path.is_file():
        return 2, [f"SETUP ERROR: manifest not found: {manifest_path}"]
    try:
        doc = loads_strict_json(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return 2, [f"SETUP ERROR: cannot parse manifest JSON {manifest_path}: {exc}"]
    if not isinstance(doc, dict):
        return 2, ["SETUP ERROR: manifest root must be a JSON object"]

    for key in ("schema_version", "mode", "utc_timestamp", "git", "policy", "verdict", "manifest_sha256"):
        if key not in doc:
            errors.append(f"FAIL: missing required manifest field {key!r}")
    if doc.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"FAIL: unsupported schema_version {doc.get('schema_version')!r}")

    recorded_digest = doc.get("manifest_sha256")
    expected_digest = compute_manifest_digest(doc)
    if recorded_digest != expected_digest:
        errors.append(
            f"FAIL: manifest_sha256 mismatch (recorded={recorded_digest}, computed={expected_digest})"
        )

    binaries = doc.get("binaries") or {}
    if isinstance(binaries, dict):
        for role, info in sorted(binaries.items()):
            if role not in ("target", "binary"):
                continue
            if not isinstance(info, dict) or "path" not in info or "sha256" not in info:
                errors.append(f"FAIL: malformed binaries.{role} entry")
                continue
            bpath = pathlib.Path(info["path"])
            if not bpath.is_file():
                errors.append(f"FAIL: recorded binaries.{role} missing on disk: {bpath}")
                continue
            actual_sha, _ = sha256_file(bpath)
            if actual_sha != info["sha256"]:
                errors.append(
                    f"FAIL: binaries.{role} sha256 mismatch for {bpath} "
                    f"(recorded={info['sha256']}, actual={actual_sha})"
                )

    tag = doc.get("tag")
    if tag:
        git_info = doc.get("git") or {}
        super_sha = git_info.get("super_sha")
        check_repo: pathlib.Path | None = None
        if repo_root is not None:
            check_repo = repo_root
        else:
            # 1. Default layout: <repo>/bench/checkpoints/<stamp>/manifest.json -> 3 parents up
            cand = manifest_path.resolve().parents[3] if len(manifest_path.resolve().parents) >= 4 else None
            if cand and (cand / ".git").exists():
                check_repo = cand
            # 2. Metadata recorded in manifest
            if check_repo is None and isinstance(git_info, dict):
                meta_root = git_info.get("repo_root")
                if isinstance(meta_root, str) and meta_root.strip():
                    meta_cand = pathlib.Path(meta_root)
                    if (meta_cand / ".git").exists():
                        check_repo = meta_cand
            # 3. Current working directory git toplevel
            if check_repo is None:
                rc_top, top_out, _ = git_run(pathlib.Path.cwd(), ["rev-parse", "--show-toplevel"])
                if rc_top == 0 and top_out.strip():
                    top_cand = pathlib.Path(top_out.strip())
                    if (top_cand / ".git").exists():
                        check_repo = top_cand

        if check_repo is None or not (check_repo / ".git").exists():
            errors.append(
                f"FAIL: cannot locate git repository to verify tag {tag!r} (pass --repo-root)"
            )
        else:
            rc_t, type_out, _ = git_run(check_repo, ["cat-file", "-t", f"refs/tags/{tag}"])
            if rc_t != 0:
                errors.append(f"FAIL: git tag {tag} missing in {check_repo}")
            elif type_out.strip() != "tag":
                errors.append(
                    f"FAIL: git tag {tag} is {type_out.strip()!r}, expected annotated 'tag'"
                )
            else:
                rc, out, _ = git_run(check_repo, ["rev-list", "-n", "1", f"refs/tags/{tag}"])
                if rc != 0:
                    errors.append(f"FAIL: cannot resolve git tag {tag} in {check_repo}")
                elif super_sha and out.strip().lower() != super_sha.lower():
                    errors.append(f"FAIL: git tag {tag} points to {out.strip()}, expected {super_sha}")

    if errors:
        return 1, errors
    return 0, [
        f"PASS: manifest verified ({manifest_path}), mode={doc['mode']}, "
        f"verdict={doc['verdict']}, sha256={recorded_digest[:12]}"
    ]


def parse_canary_telemetry(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise ValueError("canary produced empty stdout")
    data: Any
    try:
        data = loads_strict_json(text)
    except ValueError as exc:
        raise ValueError(f"canary stdout is not valid RFC8259 JSON ({exc}): {tail(text, 400)!r}") from exc
    if not isinstance(data, dict):
        raise ValueError("canary JSON must be an object")
    missing = [k for k in CANARY_REQUIRED_KEYS if k not in data]
    if missing:
        raise ValueError(f"canary JSON missing required keys: {', '.join(missing)}")

    canary_sha = data["canary_sha256"]
    if not isinstance(canary_sha, str) or not HEX_SHA_RE.fullmatch(canary_sha):
        raise ValueError(f"canary_sha256 must be non-empty hex string (8-128 chars), got {canary_sha!r}")

    parsed: dict[str, Any] = {"canary_sha256": canary_sha.lower()}
    for num_key in ("a_eff", "ms_per_step", "residency_pct", "tps"):
        parsed[num_key] = as_finite_float(data[num_key], num_key)
    return parsed


def classify_telemetry(
    baseline: dict[str, Any] | None,
    candidate: dict[str, Any],
    *,
    min_gain_pct: float,
    max_regression_pct: float,
    residency_floor_pct: float | None,
) -> tuple[dict[str, float | None], str, list[str]]:
    min_gain_pct = as_finite_float(min_gain_pct, "min_gain_pct")
    max_regression_pct = as_finite_float(max_regression_pct, "max_regression_pct")
    if residency_floor_pct is not None:
        residency_floor_pct = as_finite_float(residency_floor_pct, "residency_floor_pct")

    cand_tps = as_finite_float(candidate.get("tps"), "candidate.tps")
    cand_ms = as_finite_float(candidate.get("ms_per_step"), "candidate.ms_per_step")
    cand_res = as_finite_float(candidate.get("residency_pct"), "candidate.residency_pct")
    cand_aeff = as_finite_float(candidate.get("a_eff"), "candidate.a_eff")

    red: list[str] = []
    deltas: dict[str, float | None] = {
        "tps_pct": None,
        "ms_per_step_pct": None,
        "residency_pct_delta": None,
        "a_eff_delta": None,
    }

    if residency_floor_pct is not None and cand_res < residency_floor_pct:
        red.append(
            f"residency_below_floor:{cand_res:.3f}<{residency_floor_pct:.3f}"
        )

    if baseline is None:
        return deltas, ("FAIL" if red else "BASELINE"), red

    try:
        base_tps = as_finite_float(baseline.get("tps"), "baseline.tps")
    except ValueError as exc:
        red.append(f"invalid_baseline_tps:{exc}")
        base_tps = None
    else:
        if base_tps <= 0:
            red.append(f"invalid_baseline_tps:{base_tps}<=0")
            base_tps = None
        else:
            tps_pct = round((cand_tps - base_tps) / base_tps * 100.0, 4)
            if not math.isfinite(tps_pct):
                red.append("invalid_delta_tps_pct:non-finite")
            else:
                deltas["tps_pct"] = tps_pct
                if tps_pct < -max_regression_pct:
                    red.append(f"perf_regression_tps:{tps_pct:+.4f}%<-{max_regression_pct:.4f}%")

    try:
        base_ms = as_finite_float(baseline.get("ms_per_step"), "baseline.ms_per_step")
    except ValueError as exc:
        red.append(f"invalid_baseline_ms_per_step:{exc}")
        base_ms = None
    else:
        if base_ms <= 0:
            red.append(f"invalid_baseline_ms_per_step:{base_ms}<=0")
            base_ms = None
        else:
            ms_pct = round((cand_ms - base_ms) / base_ms * 100.0, 4)
            if not math.isfinite(ms_pct):
                red.append("invalid_delta_ms_per_step_pct:non-finite")
            else:
                deltas["ms_per_step_pct"] = ms_pct
                if ms_pct > max_regression_pct:
                    red.append(
                        f"perf_regression_ms_per_step:{ms_pct:+.4f}%>+{max_regression_pct:.4f}%"
                    )

    if "residency_pct" in baseline:
        try:
            base_res = as_finite_float(baseline.get("residency_pct"), "baseline.residency_pct")
            res_delta = round(cand_res - base_res, 4)
            if not math.isfinite(res_delta):
                red.append("invalid_delta_residency_pct:non-finite")
            else:
                deltas["residency_pct_delta"] = res_delta
        except ValueError as exc:
            red.append(f"invalid_baseline_residency_pct:{exc}")

    if "a_eff" in baseline:
        try:
            base_aeff = as_finite_float(baseline.get("a_eff"), "baseline.a_eff")
            aeff_delta = round(cand_aeff - base_aeff, 4)
            if not math.isfinite(aeff_delta):
                red.append("invalid_delta_a_eff:non-finite")
            else:
                deltas["a_eff_delta"] = aeff_delta
        except ValueError as exc:
            red.append(f"invalid_baseline_a_eff:{exc}")

    if red:
        has_perf = any(r.startswith("perf_regression_") for r in red)
        return deltas, ("REGRESSION" if has_perf else "FAIL"), red

    # ctmar 2026-12-28 policy: NO 5% improvement floor. Any measurable gain
    # clearing noise (>= min_gain_pct, default 0.5%) is classified IMPROVEMENT.
    if deltas["tps_pct"] is not None and deltas["tps_pct"] >= min_gain_pct:
        return deltas, "IMPROVEMENT", []
    if deltas["tps_pct"] is None and deltas["ms_per_step_pct"] is not None and deltas["ms_per_step_pct"] <= -min_gain_pct:
        return deltas, "IMPROVEMENT", []
    return deltas, "NEUTRAL", []


def finalize_and_emit(
    *,
    repo: pathlib.Path,
    manifest_dir: pathlib.Path,
    args: argparse.Namespace,
    git_state: dict[str, Any],
    manifest: dict[str, Any],
    all_pass: bool,
    tag_summary: str,
) -> tuple[int, pathlib.Path]:
    now = dt.datetime.strptime(manifest["utc_timestamp"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    slug, tag_name = compute_tag_name(args, git_state, now)
    manifest["slug"] = slug

    tag_refused_reason: str | None = None
    if not all_pass:
        tag_refused_reason = "gate-failed"
    elif args.dry_run:
        tag_refused_reason = "dry-run"
    elif args.allow_dirty:
        tag_refused_reason = "allow-dirty"
    elif args.no_tag:
        tag_refused_reason = "no-tag"

    created_tag: str | None = None
    if tag_refused_reason is None:
        if tag_exists(repo, tag_name):
            print(f"SETUP ERROR: tag already exists: {tag_name} (pass a distinct --slug)", file=sys.stderr)
            return 2, manifest_dir
        create_annotated_tag(repo, tag_name, git_state["super_sha"], tag_summary)
        created_tag = tag_name

    manifest["verdict"] = "PASS" if all_pass else "FAIL"
    manifest["tag"] = created_tag
    manifest["tag_refused_reason"] = tag_refused_reason

    stem = f"{now.strftime('%Y%m%dT%H%M%SZ')}-{git_state['sha8']}"
    try:
        manifest_path = write_immutable_manifest(manifest_dir, stem, manifest)
    except BaseException:
        if created_tag:
            delete_tag(repo, created_tag)
        raise

    if args.json:
        print(manifest_path.read_text(encoding="utf-8").strip())
    return (0 if all_pass else 1), manifest_path


def run_cpu_mode(args: argparse.Namespace) -> int:
    repo = (args.repo_root or pathlib.Path(".")).resolve()
    host = short_host()
    now = utc_now()
    manifest_dir = (args.manifest_dir or (repo / "bench" / "checkpoints")).resolve()

    try:
        git_state = inspect_git_state(repo)
    except RuntimeError as exc:
        print(f"SETUP ERROR: {exc}", file=sys.stderr)
        return 2

    clean_ok = git_state["worktree_clean"] and git_state["submodules_clean"]
    if not clean_ok and not args.allow_dirty:
        reasons = []
        if not git_state["worktree_clean"]:
            reasons.append(f"dirty worktree ({len(git_state['dirty_entries'])} entries)")
        if not git_state["submodules_clean"]:
            bad_sm = [f"{k}:{v['status']}" for k, v in git_state["submodules"].items() if v["status"] != "clean"]
            reasons.append(f"unclean submodule pin(s): {', '.join(bad_sm)}")
        print(
            f"FAIL: refusing checkpoint gate on unclean repo: {'; '.join(reasons)} "
            f"(use --allow-dirty for dry-run only; tagging stays refused)",
            file=sys.stderr,
        )
        return 1

    gates: list[dict[str, Any]] = []
    binaries: dict[str, dict[str, Any]] = {}
    build_cap: dict[str, Any] = {
        "enforced": True,
        "wrapped_systemd": False,
        "memory_max": args.memory_max,
        "nice": args.nice,
        "max_jobs": args.max_jobs,
    }
    all_pass = clean_ok or args.allow_dirty
    if not clean_ok:
        gates.append(
            make_gate_record(
                "git_cleanliness",
                ["git", "status", "--porcelain"],
                1,
                0.0,
                "SKIP",
                reason="allowed dirty via --allow-dirty (tagging refused)",
            )
        )

    binary_path: pathlib.Path | None = None
    build_rc: int | None = None
    if args.build_cmd:
        try:
            wrapped, build_cap = prepare_build_command(
                args.build_cmd,
                host=host,
                max_jobs=args.max_jobs,
                memory_max=args.memory_max,
                nice_level=args.nice,
                systemd_wrap=args.systemd_wrap,
            )
        except (ValueError, RuntimeError) as exc:
            print(f"SETUP ERROR: {exc}", file=sys.stderr)
            return 2
        rc, out, err, elapsed = run_cmd(wrapped, cwd=repo, timeout=args.build_timeout)
        build_rc = rc
        status = "PASS" if rc == 0 else "FAIL"
        gates.append(make_gate_record("build", wrapped, rc, elapsed, status, stdout=out, stderr=err))
        if rc != 0:
            all_pass = False

    if args.binary is not None:
        cand_bin = args.binary.resolve()
        if cand_bin.is_file():
            binary_path = cand_bin
            b_sha, b_bytes = sha256_file(binary_path)
            binaries["target"] = {"path": str(binary_path), "sha256": b_sha, "bytes": b_bytes}
        elif build_rc is not None and build_rc != 0:
            # Build already failed; keep binary_path=None so the FAIL manifest is still emitted.
            binary_path = None
        else:
            suffix = " after build" if args.build_cmd else ""
            print(f"SETUP ERROR: --binary not found{suffix}: {cand_bin}", file=sys.stderr)
            return 2

    if not args.skip_auto_gates:
        # 1. check_switches.py
        sw_script = repo / "tools" / "check_switches.py"
        if sw_script.is_file():
            cmd = [sys.executable, str(sw_script), str(repo)]
            rc, out, err, elapsed = run_cmd(cmd, cwd=repo, timeout=args.gate_timeout)
            gates.append(make_gate_record("check_switches", cmd, rc, elapsed, "PASS" if rc == 0 else "FAIL", stdout=out, stderr=err))
            if rc != 0:
                all_pass = False

        # 2. check_doc_citations.py
        dc_script = repo / "tools" / "check_doc_citations.py"
        if dc_script.is_file():
            cmd = [sys.executable, str(dc_script), str(repo)]
            rc, out, err, elapsed = run_cmd(cmd, cwd=repo, timeout=args.gate_timeout)
            gates.append(make_gate_record("check_doc_citations", cmd, rc, elapsed, "PASS" if rc == 0 else "FAIL", stdout=out, stderr=err))
            if rc != 0:
                all_pass = False

        # 3. fatbin_triage.py --require-clean when binary supplied
        if binary_path is not None:
            try:
                fb_tool = find_fatbin_tool(repo, args.fatbin_tool)
            except RuntimeError as exc:
                print(f"SETUP ERROR: {exc}", file=sys.stderr)
                return 2
            if fb_tool is not None:
                cmd = [sys.executable, str(fb_tool), str(binary_path), "--require-clean", args.fatbin_regex]
                rc, out, err, elapsed = run_cmd(cmd, cwd=repo, timeout=args.gate_timeout)
                gates.append(make_gate_record("fatbin_triage", cmd, rc, elapsed, "PASS" if rc == 0 else "FAIL", stdout=out, stderr=err))
                if rc != 0:
                    all_pass = False
            else:
                gates.append(
                    make_gate_record("fatbin_triage", [], None, 0.0, "SKIP", reason="fatbin_triage.py not found in repo")
                )

        # 4. final_parse_test when supplied or next to binary
        fp_bin = args.final_parse_bin.resolve() if args.final_parse_bin else find_sibling_exec(binary_path, "final_parse_test")
        if fp_bin is not None:
            if not fp_bin.is_file():
                print(f"SETUP ERROR: --final-parse-bin not found: {fp_bin}", file=sys.stderr)
                return 2
            cmd = [str(fp_bin)]
            rc, out, err, elapsed = run_cmd(cmd, cwd=repo, timeout=args.gate_timeout)
            gates.append(make_gate_record("final_parse_test", cmd, rc, elapsed, "PASS" if rc == 0 else "FAIL", stdout=out, stderr=err))
            if rc != 0:
                all_pass = False

        # 5. frontend/tests/e2e.sh when frontend binary supplied/found and vocab exists
        e2e_script = repo / "frontend" / "tests" / "e2e.sh"
        fe_bin = args.frontend_bin.resolve() if args.frontend_bin else find_sibling_exec(binary_path, "unbiased-strata")
        if e2e_script.is_file() and fe_bin is not None:
            vocab = args.vocab_model.resolve() if args.vocab_model else (repo / "third_party/llama.cpp/models/ggml-vocab-qwen35.gguf")
            if vocab.is_file():
                cmd = ["bash", str(e2e_script), str(fe_bin), str(vocab)]
                rc, out, err, elapsed = run_cmd(cmd, cwd=repo, timeout=args.gate_timeout)
                gates.append(make_gate_record("frontend_e2e", cmd, rc, elapsed, "PASS" if rc == 0 else "FAIL", stdout=out, stderr=err))
                if rc != 0:
                    all_pass = False
            else:
                gates.append(make_gate_record("frontend_e2e", [], None, 0.0, "SKIP", reason=f"vocab model missing: {vocab}"))

        # 6. Optional ctest dir
        if args.ctest_dir is not None:
            ctest_dir = args.ctest_dir.resolve()
            if not ctest_dir.is_dir():
                print(f"SETUP ERROR: --ctest-dir not found: {ctest_dir}", file=sys.stderr)
                return 2
            cmd = ["ctest", "--test-dir", str(ctest_dir), "--output-on-failure"]
            rc, out, err, elapsed = run_cmd(cmd, cwd=repo, timeout=args.gate_timeout)
            gates.append(make_gate_record("ctest", cmd, rc, elapsed, "PASS" if rc == 0 else "FAIL", stdout=out, stderr=err))
            if rc != 0:
                all_pass = False

    # Custom --gate-cmd list
    for idx, raw in enumerate(args.gate_cmd, start=1):
        gname, gcmd = parse_gate_spec(raw, idx)
        rc, out, err, elapsed = run_cmd(gcmd, cwd=repo, timeout=args.gate_timeout, shell=True)
        gates.append(make_gate_record(gname, gcmd, rc, elapsed, "PASS" if rc == 0 else "FAIL", stdout=out, stderr=err))
        if rc != 0:
            all_pass = False

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": "cpu",
        "utc_timestamp": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": host,
        "dry_run": bool(args.dry_run),
        "allow_dirty": bool(args.allow_dirty),
        "git": git_state,
        "policy": make_policy_block(args),
        "build_cap": build_cap,
        "binaries": binaries,
        "gates": gates,
        "gpu_boundary": None,
    }

    summary = (
        f"UnbiasedHalo CPU checkpoint {'PASS' if all_pass else 'FAIL'} "
        f"at {git_state['super_sha']} on {host} ({len(gates)} gate(s))"
    )
    rc, manifest_path = finalize_and_emit(
        repo=repo,
        manifest_dir=manifest_dir,
        args=args,
        git_state=git_state,
        manifest=manifest,
        all_pass=all_pass,
        tag_summary=summary,
    )
    if not args.json:
        verdict = manifest.get("verdict", "ERROR")
        tag_str = manifest.get("tag") or f"none ({manifest.get('tag_refused_reason')})"
        print(f"{verdict}: mode=cpu sha={git_state['sha8']} tag={tag_str} manifest={manifest_path}")
        for g in gates:
            if g["status"] == "FAIL":
                print(f"  FAIL gate={g['name']} rc={g['rc']} elapsed={g['elapsed_s']}s")
    return rc


def load_prior_manifest(prior_path: pathlib.Path) -> tuple[dict[str, Any], str, dict[str, Any]]:
    doc = loads_strict_json(prior_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise RuntimeError(f"prior manifest root must be a JSON object: {prior_path}")
    for key in ("schema_version", "mode", "utc_timestamp", "git", "policy", "verdict", "manifest_sha256"):
        if key not in doc:
            raise RuntimeError(f"prior manifest missing required field {key!r}: {prior_path}")
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"prior manifest has unsupported schema_version {doc.get('schema_version')!r}: {prior_path}")
    expected = compute_manifest_digest(doc)
    if doc.get("manifest_sha256") != expected:
        raise RuntimeError(f"prior manifest self-digest mismatch: {prior_path}")
    if doc.get("mode") != "gpu-boundary":
        raise RuntimeError(
            f"prior manifest mode must be 'gpu-boundary', got {doc.get('mode')!r}: {prior_path}"
        )
    if doc.get("verdict") != "PASS":
        raise RuntimeError(
            f"prior manifest verdict must be 'PASS', got {doc.get('verdict')!r}: {prior_path}"
        )

    gb = doc.get("gpu_boundary")
    if not isinstance(gb, dict):
        raise RuntimeError(f"prior manifest missing gpu_boundary block: {prior_path}")
    ct = gb.get("candidate_telemetry")
    if not isinstance(ct, dict):
        raise RuntimeError(f"prior manifest missing gpu_boundary.candidate_telemetry: {prior_path}")

    raw_sha = ct.get("canary_sha256")
    if not isinstance(raw_sha, str) or not HEX_SHA_RE.fullmatch(raw_sha):
        raise RuntimeError(f"prior manifest has invalid/empty canary_sha256 {raw_sha!r}: {prior_path}")
    prior_sha = raw_sha.lower()

    baseline_tel: dict[str, Any] = {"canary_sha256": prior_sha}
    for num_key in ("a_eff", "ms_per_step", "residency_pct", "tps"):
        if num_key not in ct:
            raise RuntimeError(f"prior manifest candidate_telemetry missing {num_key!r}: {prior_path}")
        baseline_tel[num_key] = as_finite_float(ct[num_key], f"prior.{num_key}")
    if baseline_tel["tps"] <= 0:
        raise RuntimeError(f"prior manifest tps must be > 0, got {baseline_tel['tps']}: {prior_path}")
    if baseline_tel["ms_per_step"] <= 0:
        raise RuntimeError(
            f"prior manifest ms_per_step must be > 0, got {baseline_tel['ms_per_step']}: {prior_path}"
        )
    return doc, prior_sha, baseline_tel


def _perform_rollback(
    backup_path: pathlib.Path,
    binary_path: pathlib.Path,
    orig_sha: str,
    orig_mode: int,
    red_reasons: list[str],
) -> tuple[bool, bool, str | None, bool]:
    """Restore backup_path -> binary_path preserving orig_mode and verify sha256."""
    try:
        atomic_copy_file(backup_path, binary_path, mode=orig_mode)
        restored_sha, _ = sha256_file(binary_path)
        rollback_verified = restored_sha == orig_sha
        rolled_back = rollback_verified
        if not rollback_verified:
            red_reasons.append(f"rollback_sha256_mismatch:{restored_sha}!={orig_sha}")
            return True, rolled_back, restored_sha, False
        return False, rolled_back, restored_sha, True
    except Exception as exc:
        red_reasons.append(f"rollback_exception:{exc}")
        return True, False, None, False


def run_gpu_boundary_mode(args: argparse.Namespace) -> int:
    repo = (args.repo_root or pathlib.Path(".")).resolve()
    host = short_host()
    now = utc_now()
    manifest_dir = (args.manifest_dir or (repo / "bench" / "checkpoints")).resolve()

    if not args.binary or not args.candidate or not args.canary_cmd:
        print("SETUP ERROR: --mode gpu-boundary requires --binary, --candidate, and --canary-cmd", file=sys.stderr)
        return 2
    binary_path = args.binary.resolve()
    candidate_path = args.candidate.resolve()
    if not binary_path.is_file():
        print(f"SETUP ERROR: --binary not found: {binary_path}", file=sys.stderr)
        return 2
    if not candidate_path.is_file():
        print(f"SETUP ERROR: --candidate not found: {candidate_path}", file=sys.stderr)
        return 2
    if binary_path == candidate_path:
        print("SETUP ERROR: --binary and --candidate must be distinct paths", file=sys.stderr)
        return 2

    # Validate --backup-suffix BEFORE touching any file.
    try:
        backup_path = validate_backup_suffix(args.backup_suffix, binary_path, candidate_path)
    except ValueError as exc:
        print(f"SETUP ERROR: {exc}", file=sys.stderr)
        return 2

    # Validate numeric threshold flags are finite.
    try:
        as_finite_float(args.min_gain_pct, "--min-gain-pct")
        as_finite_float(args.max_regression_pct, "--max-regression-pct")
        if args.residency_floor_pct is not None:
            as_finite_float(args.residency_floor_pct, "--residency-floor-pct")
    except ValueError as exc:
        print(f"SETUP ERROR: {exc}", file=sys.stderr)
        return 2

    # Refuse live binary swap under --allow-dirty (must use --dry-run).
    if args.allow_dirty and not args.dry_run:
        print(
            "SETUP ERROR: --allow-dirty in --mode gpu-boundary requires --dry-run "
            "(live binary swap refused on dirty/allow-dirty run)",
            file=sys.stderr,
        )
        return 2

    try:
        git_state = inspect_git_state(repo)
    except RuntimeError as exc:
        print(f"SETUP ERROR: {exc}", file=sys.stderr)
        return 2

    clean_ok = git_state["worktree_clean"] and git_state["submodules_clean"]
    if not clean_ok and not args.allow_dirty:
        print(
            "FAIL: refusing gpu-boundary checkpoint on unclean repo "
            "(use --allow-dirty --dry-run for inspection only; live swap and tagging refused)",
            file=sys.stderr,
        )
        return 1

    # Validate slug/tag name and check tag collision BEFORE touching/swapping the live binary.
    try:
        _, planned_tag_name = compute_tag_name(args, git_state, now)
    except ValueError as exc:
        print(f"SETUP ERROR: {exc}", file=sys.stderr)
        return 2
    if not args.dry_run and not args.allow_dirty and not args.no_tag:
        if tag_exists(repo, planned_tag_name):
            print(
                f"SETUP ERROR: tag already exists: {planned_tag_name} (pass a distinct --slug)",
                file=sys.stderr,
            )
            return 2

    prior_manifest_str: str | None = None
    prior_canary_sha: str | None = None
    baseline_tel: dict[str, Any] | None = None
    if args.prior_manifest is not None:
        p_path = args.prior_manifest.resolve()
        if not p_path.is_file():
            print(f"SETUP ERROR: --prior-manifest not found: {p_path}", file=sys.stderr)
            return 2
        try:
            _, prior_canary_sha, baseline_tel = load_prior_manifest(p_path)
            prior_manifest_str = str(p_path)
        except Exception as exc:
            print(f"SETUP ERROR: invalid --prior-manifest: {exc}", file=sys.stderr)
            return 2

    if args.expected_canary_sha256 is not None:
        exp = args.expected_canary_sha256.strip().lower()
        if not exp or not HEX_SHA_RE.fullmatch(exp):
            print(
                f"SETUP ERROR: --expected-canary-sha256 must be a non-empty hex string (8-128 chars), "
                f"got {args.expected_canary_sha256!r}",
                file=sys.stderr,
            )
            return 2
        if prior_canary_sha and prior_canary_sha != exp:
            print(
                f"SETUP ERROR: --expected-canary-sha256 ({exp}) conflicts with prior manifest ({prior_canary_sha})",
                file=sys.stderr,
            )
            return 2
        prior_canary_sha = exp

    orig_mode = stat.S_IMODE(binary_path.stat().st_mode)
    orig_sha, orig_bytes = sha256_file(binary_path)
    cand_sha, cand_bytes = sha256_file(candidate_path)

    gates: list[dict[str, Any]] = []
    red_reasons: list[str] = []
    swapped = False
    rolled_back = False
    rollback_attempted = False
    rollback_catastrophic = False
    restored_sha: str | None = None
    rollback_verified: bool | None = None
    cand_tel: dict[str, Any] | None = None
    deltas: dict[str, float | None] = {
        "tps_pct": None,
        "ms_per_step_pct": None,
        "residency_pct_delta": None,
        "a_eff_delta": None,
    }
    classification = "FAIL"
    all_pass = False

    # Step 1: fatbin_triage spill check on candidate BEFORE touching installed binary
    if not args.skip_fatbin:
        try:
            fb_tool = find_fatbin_tool(repo, args.fatbin_tool)
        except RuntimeError as exc:
            print(f"SETUP ERROR: {exc}", file=sys.stderr)
            return 2
        if fb_tool is not None:
            fb_cmd = [sys.executable, str(fb_tool), str(candidate_path), "--require-clean", args.fatbin_regex]
            rc, out, err, elapsed = run_cmd(fb_cmd, cwd=repo, timeout=args.gate_timeout)
            gates.append(make_gate_record("fatbin_triage", fb_cmd, rc, elapsed, "PASS" if rc == 0 else "FAIL", stdout=out, stderr=err))
            if rc != 0:
                red_reasons.append(f"fatbin_spill_regression:rc={rc}")
        else:
            gates.append(make_gate_record("fatbin_triage", [], None, 0.0, "SKIP", reason="fatbin_triage.py not found in repo"))

    backup_sha: str | None = None
    post_swap_committed = False
    unexpected_exc: BaseException | None = None
    rc = 1
    manifest_path: pathlib.Path | None = None
    manifest: dict[str, Any] | None = None

    try:
        # Step 2: Atomic backup + swap (skipped on dry-run or pre-swap RED)
        if not red_reasons and not args.dry_run:
            backup_sha = atomic_copy_file(binary_path, backup_path, mode=orig_mode)
            atomic_copy_file(candidate_path, binary_path, mode=orig_mode)
            swapped = True

        # Step 3: Run canary command (against swapped binary, or candidate on dry-run)
        canary_target = binary_path if swapped else candidate_path
        if not red_reasons:
            cenv = dict(os.environ)
            cenv["CKPT_BINARY"] = str(canary_target)
            cenv["CKPT_CANDIDATE"] = str(candidate_path)
            cenv["CKPT_BACKUP"] = str(backup_path)
            cenv["CKPT_STAGE"] = "post-swap" if swapped else "dry-run"
            rc_can, out, err, elapsed = run_cmd(
                args.canary_cmd, cwd=repo, env=cenv, timeout=args.canary_timeout, shell=True
            )
            if rc_can != 0:
                red_reasons.append(f"canary_rc_nonzero:rc={rc_can}")
                gates.append(make_gate_record("canary", args.canary_cmd, rc_can, elapsed, "FAIL", stdout=out, stderr=err))
            else:
                try:
                    cand_tel = parse_canary_telemetry(out)
                except ValueError as exc:
                    red_reasons.append(f"canary_invalid_json:{exc}")
                    gates.append(
                        make_gate_record("canary", args.canary_cmd, rc_can, elapsed, "FAIL", reason=str(exc), stdout=out, stderr=err)
                    )
                else:
                    gates.append(make_gate_record("canary", args.canary_cmd, rc_can, elapsed, "PASS", stdout=out, stderr=err))
                    cand_sha_val = cand_tel.get("canary_sha256", "")
                    if not isinstance(cand_sha_val, str) or not cand_sha_val.strip():
                        red_reasons.append("canary_sha256_empty")
                    elif prior_canary_sha is not None and cand_sha_val.lower() != prior_canary_sha:
                        red_reasons.append(
                            f"canary_sha256_mismatch:{cand_sha_val}!={prior_canary_sha}"
                        )
                    deltas, cls_from_tel, tel_red = classify_telemetry(
                        baseline_tel,
                        cand_tel,
                        min_gain_pct=args.min_gain_pct,
                        max_regression_pct=args.max_regression_pct,
                        residency_floor_pct=args.residency_floor_pct,
                    )
                    red_reasons.extend(tel_red)
                    if red_reasons:
                        has_perf = any(r.startswith("perf_regression_") for r in red_reasons)
                        classification = "REGRESSION" if has_perf else "FAIL"
                    else:
                        classification = cls_from_tel

        all_pass = len(red_reasons) == 0

        # Step 4: Automatic rollback on ANY RED gate after swap (before manifest write)
        if swapped and not all_pass:
            rollback_attempted = True
            rollback_catastrophic, rolled_back, restored_sha, rollback_verified = _perform_rollback(
                backup_path, binary_path, orig_sha, orig_mode, red_reasons
            )

        final_sha, final_bytes = sha256_file(binary_path)
        binaries: dict[str, dict[str, Any]] = {
            "target": {"path": str(binary_path), "sha256": final_sha, "bytes": final_bytes},
            "pre_swap": {"path": str(binary_path), "sha256": orig_sha, "bytes": orig_bytes},
            "candidate": {"path": str(candidate_path), "sha256": cand_sha, "bytes": cand_bytes},
        }
        if backup_sha is not None:
            binaries["backup"] = {"path": str(backup_path), "sha256": backup_sha, "bytes": orig_bytes}

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "mode": "gpu-boundary",
            "utc_timestamp": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "host": host,
            "dry_run": bool(args.dry_run),
            "allow_dirty": bool(args.allow_dirty),
            "git": git_state,
            "policy": make_policy_block(args),
            "build_cap": None,
            "binaries": binaries,
            "gates": gates,
            "gpu_boundary": {
                "prior_manifest": prior_manifest_str,
                "prior_canary_sha256": prior_canary_sha,
                "baseline_telemetry": baseline_tel,
                "candidate_telemetry": cand_tel,
                "deltas": deltas,
                "classification": classification,
                "red_reasons": red_reasons,
                "swapped": swapped,
                "rolled_back": rolled_back,
                "restored_sha256": restored_sha,
                "rollback_verified": rollback_verified,
            },
        }

        summary = (
            f"UnbiasedHalo GPU-boundary checkpoint {'PASS' if all_pass else 'RED'} "
            f"({classification}) at {git_state['super_sha']} on {host}"
        )
        rc, manifest_path = finalize_and_emit(
            repo=repo,
            manifest_dir=manifest_dir,
            args=args,
            git_state=git_state,
            manifest=manifest,
            all_pass=all_pass,
            tag_summary=summary,
        )
        if all_pass and rc == 0:
            post_swap_committed = True
    except BaseException as exc:
        unexpected_exc = exc
        red_reasons.append(f"post_swap_exception:{type(exc).__name__}:{exc}")
        all_pass = False
        classification = "FAIL"
    finally:
        if swapped and not post_swap_committed and not rollback_attempted:
            rollback_attempted = True
            rollback_catastrophic, rolled_back, restored_sha, rollback_verified = _perform_rollback(
                backup_path, binary_path, orig_sha, orig_mode, red_reasons
            )

    if unexpected_exc is not None:
        if isinstance(unexpected_exc, (KeyboardInterrupt, SystemExit)):
            raise unexpected_exc
        print(
            f"FAIL: unhandled error in gpu-boundary ({type(unexpected_exc).__name__}: {unexpected_exc}); "
            f"swapped={swapped} rolled_back={rolled_back} rollback_verified={rollback_verified}",
            file=sys.stderr,
        )
        return 3 if rollback_catastrophic else 1

    if not args.json and manifest is not None and manifest_path is not None:
        verdict = manifest.get("verdict", "ERROR")
        tag_str = manifest.get("tag") or f"none ({manifest.get('tag_refused_reason')})"
        print(
            f"{verdict}: mode=gpu-boundary class={classification} rolled_back={rolled_back} "
            f"sha={git_state['sha8']} tag={tag_str} manifest={manifest_path}"
        )
        for r in red_reasons:
            print(f"  RED: {r}")
    if rollback_catastrophic:
        return 3
    return rc


def run_selftest() -> int:
    """Fast self-contained smoke check in an isolated temp git repo."""
    with tempfile.TemporaryDirectory(prefix="ckpt_selftest_") as td:
        root = pathlib.Path(td)
        repo = root / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@local"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "test"], check=True)
        (repo / "README.md").write_text("selftest\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

        # 1. CPU happy path + verify-manifest
        rc = main([
            "--mode", "cpu", "--repo-root", str(repo), "--slug", "selftest",
            "--skip-auto-gates", "--gate-cmd", "smoke=true",
        ])
        if rc != 0:
            print("SELFTEST FAIL: cpu happy path returned", rc, file=sys.stderr)
            return 1
        manifests = list((repo / "bench" / "checkpoints").glob("*/manifest.json"))
        if len(manifests) != 1:
            print("SELFTEST FAIL: expected 1 manifest", file=sys.stderr)
            return 1
        v_rc, v_msgs = verify_manifest_file(manifests[0], repo_root=repo)
        if v_rc != 0:
            print("SELFTEST FAIL: verify_manifest failed:", v_msgs, file=sys.stderr)
            return 1

        # 2. Dirty tree must fail closed and refuse new tag
        (repo / "dirty.txt").write_text("x", encoding="utf-8")
        rc_dirty = main([
            "--mode", "cpu", "--repo-root", str(repo), "--slug", "dirty",
            "--skip-auto-gates", "--gate-cmd", "smoke=true",
        ])
        if rc_dirty == 0:
            print("SELFTEST FAIL: dirty tree passed", file=sys.stderr)
            return 1

    print("PASS: checkpoint_gate selftest")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="On-demand build-boundary checkpoint gate for UnbiasedHalo (stdlib Python 3, fail-closed)."
    )
    p.add_argument("--mode", choices=("cpu", "gpu-boundary"), help="Checkpoint gate mode.")
    p.add_argument("--repo-root", type=pathlib.Path, default=None, help="Git repository root (default: '.').")
    p.add_argument("--manifest-dir", type=pathlib.Path, default=None, help="Override bench/checkpoints directory.")
    p.add_argument("--slug", default=None, help="Tag slug for ckpt/<YYYYMMDD>-<slug>-<sha8>.")
    p.add_argument("--tag-prefix", default=DEFAULT_TAG_PREFIX, help="Tag prefix (default: ckpt).")
    p.add_argument("--no-tag", action="store_true", help="Do not create a git tag even on PASS.")
    p.add_argument("--dry-run", action="store_true", help="Do not tag (and in gpu-boundary, do not swap binary).")
    p.add_argument("--allow-dirty", action="store_true", help="Allow dirty repo inspection; MUST refuse to tag.")
    p.add_argument("--json", action="store_true", help="Print manifest JSON to stdout.")

    # CPU mode options
    p.add_argument("--build-cmd", default=None, help="Build command (capped on node3 via systemd-run + nice -n 19 + <= -j4).")
    p.add_argument("--build-timeout", type=int, default=1800, help="Build timeout seconds (default: 1800).")
    p.add_argument("--gate-cmd", action="append", default=[], help="Extra gate command (repeatable; optional 'name=cmd').")
    p.add_argument("--gate-timeout", type=int, default=600, help="Per-gate timeout seconds (default: 600).")
    p.add_argument("--skip-auto-gates", action="store_true", help="Skip auto-detected repo gates.")
    p.add_argument("--final-parse-bin", type=pathlib.Path, default=None, help="Path to final_parse_test binary.")
    p.add_argument("--frontend-bin", type=pathlib.Path, default=None, help="Path to unbiased-strata binary for e2e.sh.")
    p.add_argument("--vocab-model", type=pathlib.Path, default=None, help="Vocab GGUF path for frontend/tests/e2e.sh.")
    p.add_argument("--ctest-dir", type=pathlib.Path, default=None, help="Optional build dir to run ctest against.")
    p.add_argument("--fatbin-tool", type=pathlib.Path, default=None, help="Override path to fatbin_triage.py.")
    p.add_argument("--fatbin-regex", default=DEFAULT_FATBIN_REGEX, help="Regex for fatbin_triage --require-clean.")
    p.add_argument("--skip-fatbin", action="store_true", help="Skip fatbin_triage check in gpu-boundary mode.")
    p.add_argument("--max-jobs", type=int, default=DEFAULT_MAX_JOBS, help="Max allowed -j parallelism (default: 4).")
    p.add_argument("--memory-max", default=DEFAULT_MEMORY_MAX, help="systemd-run MemoryMax cap (default: 16G).")
    p.add_argument("--nice", type=int, default=DEFAULT_NICE, help="nice level for builds (default: 19).")
    p.add_argument(
        "--systemd-wrap",
        choices=("auto", "on", "off"),
        default="auto",
        help="Wrap --build-cmd with systemd-run --user --scope (default: auto; mandatory on node3).",
    )

    # GPU-boundary options
    p.add_argument("--binary", type=pathlib.Path, default=None, help="Installed target binary (or ELF for cpu fatbin audit).")
    p.add_argument("--candidate", type=pathlib.Path, default=None, help="New candidate binary for gpu-boundary swap.")
    p.add_argument("--prior-manifest", type=pathlib.Path, default=None, help="Prior checkpoint manifest.json.")
    p.add_argument("--expected-canary-sha256", default=None, help="Expected T=0 canary sha256 (optional override).")
    p.add_argument("--canary-cmd", default=None, help="Canary command outputting JSON telemetry on stdout.")
    p.add_argument("--canary-timeout", type=int, default=600, help="Canary timeout seconds (default: 600).")
    p.add_argument("--backup-suffix", default=DEFAULT_BACKUP_SUFFIX, help="Backup suffix (default: .ckpt-bak).")
    p.add_argument(
        "--min-gain-pct",
        type=float,
        default=DEFAULT_MIN_GAIN_PCT,
        help="Low improvement floor %% (ctmar 2026-12-28 policy, default: 0.5, NO 5%% floor).",
    )
    p.add_argument(
        "--max-regression-pct",
        type=float,
        default=DEFAULT_MAX_REGRESSION_PCT,
        help="Max allowed perf regression %% before RED+rollback (default: 1.0).",
    )
    p.add_argument(
        "--residency-floor-pct",
        type=float,
        default=None,
        help="Minimum allowed residency_pct before RED+rollback (default: disabled).",
    )

    # Standalone modes
    p.add_argument("--verify-manifest", type=pathlib.Path, default=None, help="Verify an existing manifest.json.")
    p.add_argument("--selftest", action="store_true", help="Run built-in isolated temp-repo smoke test.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest()
    if args.verify_manifest is not None:
        rc, msgs = verify_manifest_file(
            args.verify_manifest.resolve(),
            repo_root=args.repo_root.resolve() if args.repo_root else None,
        )
        for line in msgs:
            print(line, file=sys.stdout if rc == 0 else sys.stderr)
        return rc
    if args.mode == "cpu":
        return run_cpu_mode(args)
    if args.mode == "gpu-boundary":
        return run_gpu_boundary_mode(args)
    parser.error("specify one of --mode {cpu,gpu-boundary}, --verify-manifest <path>, or --selftest")
    return 2


if __name__ == "__main__":
    sys.exit(main())
