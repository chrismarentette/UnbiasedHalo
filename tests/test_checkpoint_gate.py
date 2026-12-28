#!/usr/bin/env python3
"""Unit tests and planted-failure negative controls for tools/checkpoint_gate.py.

Runs strictly inside isolated temporary git repositories (never touches real
repo tags, binaries, or bench/checkpoints/). Zero external dependencies.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shlex
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import checkpoint_gate as cg  # noqa: E402


def git(repo: pathlib.Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def list_ckpt_tags(repo: pathlib.Path) -> list[str]:
    out = git(repo, "tag", "-l", "ckpt/*")
    return [line for line in out.splitlines() if line.strip()]


def make_canary_cmd(payload: dict[str, object], rc: int = 0) -> str:
    encoded = json.dumps(payload)
    code = f"import sys; sys.stdout.write({encoded!r}); sys.exit({rc})"
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"


def make_repo(base: pathlib.Path, name: str = "repo") -> pathlib.Path:
    repo = base / name
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    git(repo, "config", "user.email", "test@local")
    git(repo, "config", "user.name", "Checkpoint Test")
    (repo / "README.md").write_text("isolated test repo\n", encoding="utf-8")
    (repo / "tools").mkdir(exist_ok=True)
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "initial commit")
    return repo


def write_stub_tool(repo: pathlib.Path, rel: str, rc: int = 0, msg: str = "ok") -> pathlib.Path:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"#!/usr/bin/env python3\nimport sys\nprint({msg!r})\nsys.exit({rc})\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def load_single_manifest(repo: pathlib.Path) -> tuple[pathlib.Path, dict]:
    manifests = sorted((repo / "bench" / "checkpoints").glob("*/manifest.json"))
    assert len(manifests) == 1, f"expected 1 manifest, found {manifests}"
    return manifests[0], json.loads(manifests[0].read_text(encoding="utf-8"))


class CheckpointGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="ckpt_gate_test_")
        self.tmp = pathlib.Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(TOOLS_DIR / "checkpoint_gate.py"), *args],
            capture_output=True,
            text=True,
        )

    # (a) Dirty worktree -> non-zero exit, refuses to create ckpt/* tag.
    def test_negctl_a_dirty_worktree_refuses_tag(self) -> None:
        repo = make_repo(self.tmp)
        (repo / "uncommitted.txt").write_text("dirty\n", encoding="utf-8")

        res = self._run_cli("--mode", "cpu", "--repo-root", str(repo), "--slug", "dirty")
        self.assertNotEqual(res.returncode, 0)
        self.assertEqual(list_ckpt_tags(repo), [])

        # --allow-dirty allows dry-run inspection, MUST STILL refuse to tag.
        res_allow = self._run_cli(
            "--mode", "cpu", "--repo-root", str(repo), "--slug", "dirty-allow",
            "--allow-dirty", "--skip-auto-gates", "--gate-cmd", "noop=true",
        )
        self.assertEqual(res_allow.returncode, 0, msg=res_allow.stderr)
        self.assertEqual(list_ckpt_tags(repo), [])
        _, doc = load_single_manifest(repo)
        self.assertIsNone(doc["tag"])
        self.assertEqual(doc["tag_refused_reason"], "allow-dirty")

    # (a2) Unclean submodule pin (moved HEAD vs gitlink) -> non-zero, refuses to tag.
    def test_negctl_a2_dirty_submodule_pin_refuses_tag(self) -> None:
        sub = make_repo(self.tmp, "sub_origin")
        repo = make_repo(self.tmp, "super")
        subprocess.run(
            ["git", "-c", "protocol.file.allow=always", "-C", str(repo),
             "submodule", "add", "-q", str(sub), "third_party/sub"],
            check=True,
        )
        git(repo, "commit", "-q", "-m", "add submodule")

        # Advance submodule HEAD away from superproject gitlink pin.
        sub_wt = repo / "third_party" / "sub"
        (sub_wt / "drift.txt").write_text("pin drift\n", encoding="utf-8")
        git(sub_wt, "add", "drift.txt")
        git(sub_wt, "commit", "-q", "-m", "drift commit")

        res = self._run_cli("--mode", "cpu", "--repo-root", str(repo), "--slug", "sm-drift")
        self.assertNotEqual(res.returncode, 0)
        self.assertEqual(list_ckpt_tags(repo), [])

    # (b) Failing CPU/doc/switch gate -> non-zero exit, refuses to tag.
    def test_negctl_b_failing_switch_and_doc_gate_refuses_tag(self) -> None:
        repo = make_repo(self.tmp)
        write_stub_tool(repo, "tools/check_switches.py", rc=1, msg="FAIL: UNREGISTERED FOO")
        write_stub_tool(repo, "tools/check_doc_citations.py", rc=0, msg="PASS")
        git(repo, "add", ".")
        git(repo, "commit", "-q", "-m", "add failing switch gate")

        res = self._run_cli("--mode", "cpu", "--repo-root", str(repo), "--slug", "bad-sw")
        self.assertEqual(res.returncode, 1, msg=res.stdout + res.stderr)
        self.assertEqual(list_ckpt_tags(repo), [])
        _, doc = load_single_manifest(repo)
        self.assertEqual(doc["verdict"], "FAIL")
        self.assertIsNone(doc["tag"])
        self.assertEqual(doc["tag_refused_reason"], "gate-failed")
        by_name = {g["name"]: g for g in doc["gates"]}
        self.assertEqual(by_name["check_switches"]["rc"], 1)
        self.assertEqual(by_name["check_switches"]["status"], "FAIL")
        self.assertEqual(by_name["check_doc_citations"]["status"], "PASS")

    # (c) Simulated ELF spill failure -> non-zero exit, refuses to tag.
    def test_negctl_c_elf_spill_failure_refuses_tag(self) -> None:
        repo = make_repo(self.tmp)
        write_stub_tool(repo, "tools/fatbin_triage.py", rc=1, msg="FAIL: spill-bound vgpr_spill=4")
        git(repo, "add", ".")
        git(repo, "commit", "-q", "-m", "add spill gate")

        fake_bin = self.tmp / "strata-fake"
        fake_bin.write_bytes(b"\x7fELF-fake-binary")

        res = self._run_cli(
            "--mode", "cpu",
            "--repo-root", str(repo),
            "--slug", "spill",
            "--binary", str(fake_bin),
        )
        self.assertEqual(res.returncode, 1, msg=res.stdout + res.stderr)
        self.assertEqual(list_ckpt_tags(repo), [])
        _, doc = load_single_manifest(repo)
        self.assertEqual(doc["verdict"], "FAIL")
        self.assertIsNone(doc["tag"])
        by_name = {g["name"]: g for g in doc["gates"]}
        self.assertEqual(by_name["fatbin_triage"]["status"], "FAIL")
        self.assertEqual(by_name["fatbin_triage"]["rc"], 1)

    # (c2) GPU-boundary ELF spill failure -> pre-swap halt, original binary intact, no tag.
    def test_negctl_c2_gpu_boundary_spill_halts_without_swap(self) -> None:
        repo = make_repo(self.tmp)
        write_stub_tool(repo, "tools/fatbin_triage.py", rc=1, msg="FAIL: spill regression")
        git(repo, "add", ".")
        git(repo, "commit", "-q", "-m", "add spill gate")

        orig_bytes = b"ORIGINAL_GOOD_BINARY_V1"
        cand_bytes = b"SPILLING_CANDIDATE_V2"
        installed = self.tmp / "strata"
        candidate = self.tmp / "strata.cand"
        installed.write_bytes(orig_bytes)
        candidate.write_bytes(cand_bytes)

        canary_cmd = make_canary_cmd({
            "canary_sha256": "abcd1234" * 8,
            "a_eff": 0.78,
            "ms_per_step": 10.0,
            "residency_pct": 99.0,
            "tps": 50.0,
        })
        res = self._run_cli(
            "--mode", "gpu-boundary",
            "--repo-root", str(repo),
            "--slug", "gpu-spill",
            "--binary", str(installed),
            "--candidate", str(candidate),
            "--canary-cmd", canary_cmd,
        )
        self.assertEqual(res.returncode, 1, msg=res.stdout + res.stderr)
        self.assertEqual(installed.read_bytes(), orig_bytes)
        self.assertEqual(list_ckpt_tags(repo), [])
        _, doc = load_single_manifest(repo)
        self.assertFalse(doc["gpu_boundary"]["swapped"])
        self.assertIn("fatbin_spill_regression:rc=1", doc["gpu_boundary"]["red_reasons"])

    # (d) GPU-boundary T=0 canary sha256 mismatch -> auto rollback to exact .ckpt-bak bytes/sha256.
    def test_negctl_d_gpu_canary_sha_mismatch_auto_rollbacks(self) -> None:
        repo = make_repo(self.tmp)
        orig_bytes = b"ORIGINAL_BINARY_EXACT_BYTES_123456"
        cand_bytes = b"BAD_PARITY_CANDIDATE_987654"
        installed = self.tmp / "strata"
        candidate = self.tmp / "strata.cand"
        installed.write_bytes(orig_bytes)
        installed.chmod(0o755)
        candidate.write_bytes(cand_bytes)
        orig_sha = sha256_bytes(orig_bytes)

        # First establish baseline checkpoint manifest.
        prior_sha = "11112222" * 8
        base_canary = make_canary_cmd({
            "canary_sha256": prior_sha,
            "a_eff": 0.80,
            "ms_per_step": 20.0,
            "residency_pct": 98.5,
            "tps": 50.0,
        })
        res_base = self._run_cli(
            "--mode", "gpu-boundary",
            "--repo-root", str(repo),
            "--slug", "base",
            "--binary", str(installed),
            "--candidate", str(candidate),
            "--canary-cmd", base_canary,
        )
        self.assertEqual(res_base.returncode, 0, msg=res_base.stderr)
        prior_path, prior_doc = load_single_manifest(repo)
        self.assertEqual(prior_doc["gpu_boundary"]["classification"], "BASELINE")

        # Now install a known "pre-swap" original binary before running mismatching candidate.
        installed.write_bytes(orig_bytes)
        installed.chmod(0o755)
        bad_canary = make_canary_cmd({
            "canary_sha256": "deadbeef" * 8,
            "a_eff": 0.80,
            "ms_per_step": 19.0,
            "residency_pct": 99.0,
            "tps": 55.0,
        })
        # Use a separate candidate dir and fresh manifest dir for clean assertion.
        mdir = self.tmp / "manifests_d"
        res_bad = self._run_cli(
            "--mode", "gpu-boundary",
            "--repo-root", str(repo),
            "--manifest-dir", str(mdir),
            "--slug", "bad-sha",
            "--binary", str(installed),
            "--candidate", str(candidate),
            "--prior-manifest", str(prior_path),
            "--canary-cmd", bad_canary,
        )
        self.assertEqual(res_bad.returncode, 1, msg=res_bad.stdout + res_bad.stderr)
        # Only the baseline tag should exist; bad-sha MUST refuse to tag.
        tags = list_ckpt_tags(repo)
        self.assertEqual(len(tags), 1)
        self.assertIn("-base-", tags[0])

        # Exact rollback check!
        bak_path = pathlib.Path(str(installed) + ".ckpt-bak")
        self.assertTrue(bak_path.is_file())
        self.assertEqual(bak_path.read_bytes(), orig_bytes)
        self.assertEqual(installed.read_bytes(), orig_bytes)
        self.assertEqual(sha256_bytes(installed.read_bytes()), orig_sha)
        self.assertEqual(stat.S_IMODE(installed.stat().st_mode), 0o755)

        m_list = list(mdir.glob("*/manifest.json"))
        self.assertEqual(len(m_list), 1)
        doc = json.loads(m_list[0].read_text(encoding="utf-8"))
        self.assertEqual(doc["verdict"], "FAIL")
        self.assertTrue(doc["gpu_boundary"]["swapped"])
        self.assertTrue(doc["gpu_boundary"]["rolled_back"])
        self.assertTrue(doc["gpu_boundary"]["rollback_verified"])
        self.assertEqual(doc["gpu_boundary"]["restored_sha256"], orig_sha)
        self.assertIsNone(doc["tag"])
        self.assertEqual(doc["tag_refused_reason"], "gate-failed")
        self.assertTrue(
            any(r.startswith("canary_sha256_mismatch:") for r in doc["gpu_boundary"]["red_reasons"])
        )

    # (e) Small positive gain (+0.6% TPS, below old 5% floor!) -> PASS + IMPROVEMENT.
    def test_e_low_improvement_floor_small_gain_passes(self) -> None:
        repo = make_repo(self.tmp)
        installed = self.tmp / "strata"
        cand_v1 = self.tmp / "strata.v1"
        cand_v2 = self.tmp / "strata.v2"
        installed.write_bytes(b"V0")
        cand_v1.write_bytes(b"V1")
        cand_v2.write_bytes(b"V2")

        canary_sha = "aaaa5555" * 8
        base_cmd = make_canary_cmd({
            "canary_sha256": canary_sha,
            "a_eff": 0.77,
            "ms_per_step": 20.0,
            "residency_pct": 97.0,
            "tps": 100.0,
        })
        mdir1 = self.tmp / "m_base"
        r1 = self._run_cli(
            "--mode", "gpu-boundary",
            "--repo-root", str(repo),
            "--manifest-dir", str(mdir1),
            "--slug", "v1-base",
            "--binary", str(installed),
            "--candidate", str(cand_v1),
            "--canary-cmd", base_cmd,
        )
        self.assertEqual(r1.returncode, 0, msg=r1.stderr)
        prior_manifest = next(mdir1.glob("*/manifest.json"))

        # +0.6% TPS (100.0 -> 100.6), well below the old 5% floor!
        gain_cmd = make_canary_cmd({
            "canary_sha256": canary_sha,
            "a_eff": 0.77,
            "ms_per_step": 19.88,
            "residency_pct": 97.2,
            "tps": 100.6,
        })
        mdir2 = self.tmp / "m_gain"
        r2 = self._run_cli(
            "--mode", "gpu-boundary",
            "--repo-root", str(repo),
            "--manifest-dir", str(mdir2),
            "--slug", "v2-gain",
            "--binary", str(installed),
            "--candidate", str(cand_v2),
            "--prior-manifest", str(prior_manifest),
            "--canary-cmd", gain_cmd,
        )
        self.assertEqual(r2.returncode, 0, msg=r2.stdout + r2.stderr)
        self.assertEqual(installed.read_bytes(), b"V2")

        doc = json.loads(next(mdir2.glob("*/manifest.json")).read_text(encoding="utf-8"))
        self.assertEqual(doc["verdict"], "PASS")
        self.assertEqual(doc["gpu_boundary"]["classification"], "IMPROVEMENT")
        self.assertAlmostEqual(doc["gpu_boundary"]["deltas"]["tps_pct"], 0.6, places=4)
        self.assertTrue(doc["policy"]["low_improvement_floor"])
        self.assertTrue(doc["policy"]["no_5pct_floor"])
        self.assertFalse(doc["gpu_boundary"]["rolled_back"])
        self.assertIsNotNone(doc["tag"])
        self.assertIn("-v2-gain-", doc["tag"])

    # (f) GPU-boundary perf regression (-3.0% TPS) -> RED -> auto-rollback + non-zero exit.
    def test_negctl_f_gpu_perf_regression_auto_rollbacks(self) -> None:
        repo = make_repo(self.tmp)
        installed = self.tmp / "strata"
        cand_v1 = self.tmp / "strata.v1"
        cand_bad = self.tmp / "strata.bad"
        installed.write_bytes(b"V0")
        cand_v1.write_bytes(b"V1_GOOD")
        cand_bad.write_bytes(b"V2_SLOW")

        canary_sha = "cccc7777" * 8
        base_cmd = make_canary_cmd({
            "canary_sha256": canary_sha,
            "a_eff": 0.79,
            "ms_per_step": 20.0,
            "residency_pct": 98.0,
            "tps": 100.0,
        })
        mdir1 = self.tmp / "m_base_f"
        r1 = self._run_cli(
            "--mode", "gpu-boundary",
            "--repo-root", str(repo),
            "--manifest-dir", str(mdir1),
            "--slug", "f-base",
            "--binary", str(installed),
            "--candidate", str(cand_v1),
            "--canary-cmd", base_cmd,
        )
        self.assertEqual(r1.returncode, 0, msg=r1.stderr)
        prior_manifest = next(mdir1.glob("*/manifest.json"))

        # -3.0% TPS regression (100.0 -> 97.0) with parity preserved.
        slow_cmd = make_canary_cmd({
            "canary_sha256": canary_sha,
            "a_eff": 0.79,
            "ms_per_step": 20.6,
            "residency_pct": 98.0,
            "tps": 97.0,
        })
        mdir2 = self.tmp / "m_reg_f"
        r2 = self._run_cli(
            "--mode", "gpu-boundary",
            "--repo-root", str(repo),
            "--manifest-dir", str(mdir2),
            "--slug", "f-reg",
            "--binary", str(installed),
            "--candidate", str(cand_bad),
            "--prior-manifest", str(prior_manifest),
            "--canary-cmd", slow_cmd,
        )
        self.assertEqual(r2.returncode, 1, msg=r2.stdout + r2.stderr)
        self.assertEqual(installed.read_bytes(), b"V1_GOOD")
        self.assertEqual(len(list_ckpt_tags(repo)), 1)

        doc = json.loads(next(mdir2.glob("*/manifest.json")).read_text(encoding="utf-8"))
        self.assertEqual(doc["verdict"], "FAIL")
        self.assertEqual(doc["gpu_boundary"]["classification"], "REGRESSION")
        self.assertTrue(doc["gpu_boundary"]["rolled_back"])
        self.assertTrue(doc["gpu_boundary"]["rollback_verified"])
        self.assertAlmostEqual(doc["gpu_boundary"]["deltas"]["tps_pct"], -3.0, places=4)
        self.assertIsNone(doc["tag"])

    # (g) Full happy path (--mode cpu AND --mode gpu-boundary) + manifest verify + tamper check.
    def test_g_full_happy_path_cpu_and_gpu_and_verify(self) -> None:
        repo = make_repo(self.tmp)
        write_stub_tool(repo, "tools/check_switches.py", rc=0, msg="PASS: switches")
        write_stub_tool(repo, "tools/check_doc_citations.py", rc=0, msg="PASS: docs")
        write_stub_tool(repo, "tools/fatbin_triage.py", rc=0, msg="PASS: 0-spill")
        git(repo, "add", ".")
        git(repo, "commit", "-q", "-m", "add passing gates")

        installed = self.tmp / "strata"
        cand = self.tmp / "strata.new"
        installed.write_bytes(b"OLD_BIN")
        cand.write_bytes(b"NEW_BIN")

        # 1. CPU happy path with capped --build-cmd (-j4) + auto-detected gates + custom gate.
        r_cpu = self._run_cli(
            "--mode", "cpu",
            "--repo-root", str(repo),
            "--slug", "cpu-ok",
            "--binary", str(installed),
            "--build-cmd", f"{sys.executable} -c 'print(\"build -j4 ok\")'",
            "--gate-cmd", "extra=true",
        )
        self.assertEqual(r_cpu.returncode, 0, msg=r_cpu.stdout + r_cpu.stderr)
        cpu_mpath, cpu_doc = load_single_manifest(repo)
        self.assertEqual(cpu_doc["verdict"], "PASS")
        self.assertIsNotNone(cpu_doc["tag"])
        self.assertTrue(cpu_doc["tag"].startswith("ckpt/"))
        self.assertIn("-cpu-ok-", cpu_doc["tag"])
        # Annotated tag check
        tag_type = git(repo, "cat-file", "-t", cpu_doc["tag"])
        self.assertEqual(tag_type, "tag")
        # Manifest is read-only (0o444)
        self.assertEqual(stat.S_IMODE(cpu_mpath.stat().st_mode), 0o444)
        # Verify manifest passes
        v_ok = self._run_cli("--verify-manifest", str(cpu_mpath))
        self.assertEqual(v_ok.returncode, 0, msg=v_ok.stdout + v_ok.stderr)

        # 2. GPU-boundary happy path.
        canary_cmd = make_canary_cmd({
            "canary_sha256": "9999aaaa" * 8,
            "a_eff": 0.82,
            "ms_per_step": 18.0,
            "residency_pct": 99.1,
            "tps": 110.0,
        })
        gpu_mdir = self.tmp / "gpu_manifests"
        r_gpu = self._run_cli(
            "--mode", "gpu-boundary",
            "--repo-root", str(repo),
            "--manifest-dir", str(gpu_mdir),
            "--slug", "gpu-ok",
            "--binary", str(installed),
            "--candidate", str(cand),
            "--canary-cmd", canary_cmd,
        )
        self.assertEqual(r_gpu.returncode, 0, msg=r_gpu.stdout + r_gpu.stderr)
        self.assertEqual(installed.read_bytes(), b"NEW_BIN")
        gpu_mpath = next(gpu_mdir.glob("*/manifest.json"))
        gpu_doc = json.loads(gpu_mpath.read_text(encoding="utf-8"))
        self.assertEqual(gpu_doc["verdict"], "PASS")
        self.assertIsNotNone(gpu_doc["tag"])
        self.assertIn("-gpu-ok-", gpu_doc["tag"])
        v_gpu = self._run_cli("--verify-manifest", str(gpu_mpath), "--repo-root", str(repo))
        self.assertEqual(v_gpu.returncode, 0, msg=v_gpu.stdout + v_gpu.stderr)

        # 3. Tampered manifest must fail verification!
        tampered = self.tmp / "tampered.json"
        bad_doc = dict(gpu_doc)
        bad_doc["verdict"] = "FAKE"
        tampered.write_text(json.dumps(bad_doc), encoding="utf-8")
        v_bad = self._run_cli("--verify-manifest", str(tampered), "--repo-root", str(repo))
        self.assertEqual(v_bad.returncode, 1)

    # Extra safety checks: build job cap, banned hosts, residency floor, dry-run, selftest.
    def test_build_cap_rejects_high_j_and_banned_hosts(self) -> None:
        with self.assertRaises(ValueError):
            cg.check_build_jobs_cap("cmake --build b -j8", max_jobs=4)
        with self.assertRaises(ValueError):
            cg.check_build_jobs_cap("make --jobs=12", max_jobs=4)
        with self.assertRaises(ValueError):
            cg.check_build_jobs_cap("make -j", max_jobs=4)
        # Valid cap passes
        cg.check_build_jobs_cap("cmake --build b -j4", max_jobs=4)
        with self.assertRaises(RuntimeError):
            cg.prepare_build_command("make -j4", host="node2", max_jobs=4, memory_max="16G", nice_level=19, systemd_wrap="auto")
        with self.assertRaises(RuntimeError):
            cg.prepare_build_command("make -j4", host="node1", max_jobs=4, memory_max="16G", nice_level=19, systemd_wrap="auto")
        with self.assertRaises(RuntimeError):
            cg.prepare_build_command("make -j4", host="node3", max_jobs=4, memory_max="16G", nice_level=19, systemd_wrap="off")

    def test_gpu_boundary_residency_floor_and_dry_run(self) -> None:
        repo = make_repo(self.tmp)
        installed = self.tmp / "strata"
        cand = self.tmp / "strata.cand"
        installed.write_bytes(b"KEEP_ME")
        cand.write_bytes(b"DONT_KEEP_ME")

        low_res_cmd = make_canary_cmd({
            "canary_sha256": "55556666" * 8,
            "a_eff": 0.80,
            "ms_per_step": 18.0,
            "residency_pct": 85.0,
            "tps": 100.0,
        })
        res = self._run_cli(
            "--mode", "gpu-boundary",
            "--repo-root", str(repo),
            "--slug", "res-low",
            "--binary", str(installed),
            "--candidate", str(cand),
            "--canary-cmd", low_res_cmd,
            "--residency-floor-pct", "95.0",
        )
        self.assertEqual(res.returncode, 1)
        self.assertEqual(installed.read_bytes(), b"KEEP_ME")
        self.assertEqual(list_ckpt_tags(repo), [])

        # Dry-run must NOT swap binary and must NOT tag.
        ok_cmd = make_canary_cmd({
            "canary_sha256": "55556666" * 8,
            "a_eff": 0.80,
            "ms_per_step": 18.0,
            "residency_pct": 99.0,
            "tps": 100.0,
        })
        mdir_dry = self.tmp / "m_dry"
        r_dry = self._run_cli(
            "--mode", "gpu-boundary",
            "--repo-root", str(repo),
            "--manifest-dir", str(mdir_dry),
            "--slug", "dry",
            "--dry-run",
            "--binary", str(installed),
            "--candidate", str(cand),
            "--canary-cmd", ok_cmd,
        )
        self.assertEqual(r_dry.returncode, 0, msg=r_dry.stderr)
        self.assertEqual(installed.read_bytes(), b"KEEP_ME")
        self.assertEqual(list_ckpt_tags(repo), [])

    def test_builtin_selftest(self) -> None:
        res = self._run_cli("--selftest")
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        self.assertIn("PASS: checkpoint_gate selftest", res.stdout)

    # --- R2 Finding 1 [P0]: --mode cpu --build-cmd + --binary ordering ---
    def test_r2_f1_cpu_clean_build_creates_binary_and_verifies(self) -> None:
        repo = make_repo(self.tmp)
        write_stub_tool(repo, "tools/check_switches.py", rc=0, msg="PASS")
        write_stub_tool(repo, "tools/check_doc_citations.py", rc=0, msg="PASS")
        # Fatbin stub checks that binary already exists and contains expected marker
        fb = repo / "tools" / "fatbin_triage.py"
        fb.write_text(
            "#!/usr/bin/env python3\nimport pathlib, sys\n"
            "data = pathlib.Path(sys.argv[1]).read_bytes()\n"
            "assert data == b'FRESH_BUILT_BIN', f'unexpected bytes: {data!r}'\n"
            "print('PASS: fresh')\n",
            encoding="utf-8",
        )
        fb.chmod(0o755)
        git(repo, "add", ".")
        git(repo, "commit", "-q", "-m", "add gates")

        out_bin = self.tmp / "build_out" / "strata"
        self.assertFalse(out_bin.exists())
        build_cmd = (
            f"{shlex.quote(sys.executable)} -c "
            + shlex.quote(
                f"import pathlib; p=pathlib.Path({str(out_bin)!r}); "
                f"p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b'FRESH_BUILT_BIN')"
            )
        )
        res = self._run_cli(
            "--mode", "cpu",
            "--repo-root", str(repo),
            "--slug", "clean-build",
            "--binary", str(out_bin),
            "--build-cmd", build_cmd,
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        mpath, doc = load_single_manifest(repo)
        self.assertEqual(doc["verdict"], "PASS")
        self.assertEqual(doc["binaries"]["target"]["sha256"], sha256_bytes(b"FRESH_BUILT_BIN"))
        by_name = {g["name"]: g for g in doc["gates"]}
        self.assertEqual(by_name["fatbin_triage"]["status"], "PASS")
        v_ok = self._run_cli("--verify-manifest", str(mpath))
        self.assertEqual(v_ok.returncode, 0, msg=v_ok.stdout + v_ok.stderr)

    def test_r2_f1_cpu_rebuild_hashes_post_build_binary(self) -> None:
        repo = make_repo(self.tmp)
        write_stub_tool(repo, "tools/fatbin_triage.py", rc=0, msg="PASS")
        git(repo, "add", ".")
        git(repo, "commit", "-q", "-m", "add fatbin gate")

        target_bin = self.tmp / "strata"
        target_bin.write_bytes(b"STALE_PRE_BUILD_V1")
        build_cmd = (
            f"{shlex.quote(sys.executable)} -c "
            + shlex.quote(
                f"import pathlib; pathlib.Path({str(target_bin)!r}).write_bytes(b'REBUILT_POST_BUILD_V2')"
            )
        )
        res = self._run_cli(
            "--mode", "cpu",
            "--repo-root", str(repo),
            "--slug", "rebuild",
            "--binary", str(target_bin),
            "--build-cmd", build_cmd,
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        mpath, doc = load_single_manifest(repo)
        self.assertEqual(doc["binaries"]["target"]["sha256"], sha256_bytes(b"REBUILT_POST_BUILD_V2"))
        self.assertNotEqual(doc["binaries"]["target"]["sha256"], sha256_bytes(b"STALE_PRE_BUILD_V1"))
        v_ok = self._run_cli("--verify-manifest", str(mpath))
        self.assertEqual(v_ok.returncode, 0, msg=v_ok.stdout + v_ok.stderr)

    # --- R2 Finding 2 [P0]: NaN/Inf/bool fail-closed in canary JSON ---
    def test_r2_f2_canary_nan_inf_bool_fail_closed_and_rollback(self) -> None:
        repo = make_repo(self.tmp)
        orig_bytes = b"GOOD_ORIG_V1"
        cand_bytes = b"BAD_NAN_CAND"
        installed = self.tmp / "strata"
        candidate = self.tmp / "strata.cand"
        installed.write_bytes(orig_bytes)
        installed.chmod(0o755)
        candidate.write_bytes(cand_bytes)
        orig_sha = sha256_bytes(orig_bytes)

        bad_payloads = [
            ("nan", '{"canary_sha256":"' + "a" * 64 + '","a_eff":0.8,"ms_per_step":10.0,"residency_pct":NaN,"tps":50.0}'),
            ("inf", '{"canary_sha256":"' + "a" * 64 + '","a_eff":0.8,"ms_per_step":10.0,"residency_pct":99.0,"tps":Infinity}'),
            ("ninf", '{"canary_sha256":"' + "a" * 64 + '","a_eff":0.8,"ms_per_step":-Infinity,"residency_pct":99.0,"tps":50.0}'),
            ("bool", '{"canary_sha256":"' + "a" * 64 + '","a_eff":0.8,"ms_per_step":10.0,"residency_pct":true,"tps":50.0}'),
        ]
        for label, raw_json in bad_payloads:
            with self.subTest(payload=label):
                installed.write_bytes(orig_bytes)
                installed.chmod(0o755)
                code = f"import sys; sys.stdout.write({raw_json!r})"
                canary_cmd = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
                mdir = self.tmp / f"m_{label}"
                res = self._run_cli(
                    "--mode", "gpu-boundary",
                    "--repo-root", str(repo),
                    "--manifest-dir", str(mdir),
                    "--slug", f"bad-{label}",
                    "--binary", str(installed),
                    "--candidate", str(candidate),
                    "--canary-cmd", canary_cmd,
                )
                self.assertEqual(res.returncode, 1, msg=f"{label}: {res.stdout}\n{res.stderr}")
                self.assertEqual(installed.read_bytes(), orig_bytes)
                self.assertEqual(sha256_bytes(installed.read_bytes()), orig_sha)
                self.assertEqual(list_ckpt_tags(repo), [])
                mpath = next(mdir.glob("*/manifest.json"))
                raw_manifest = mpath.read_text(encoding="utf-8")
                doc = cg.loads_strict_json(raw_manifest)
                self.assertEqual(doc["verdict"], "FAIL")
                self.assertTrue(doc["gpu_boundary"]["rolled_back"])
                self.assertTrue(doc["gpu_boundary"]["rollback_verified"])
                self.assertIsNone(doc["tag"])
                self.assertTrue(
                    any(r.startswith("canary_invalid_json:") for r in doc["gpu_boundary"]["red_reasons"])
                )

    def test_r2_f2_json_dumps_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            cg.canonical_json_bytes({"x": float("nan")})
        with self.assertRaises(ValueError):
            cg.canonical_json_bytes({"x": float("inf")})

    # --- R2 Finding 3 [P0]: gpu-boundary pre-swap validation & exception rollback ---
    def test_r2_f3_tag_collision_rejected_before_swap(self) -> None:
        repo = make_repo(self.tmp)
        orig_bytes = b"ORIG_UNTOUCHED"
        cand_bytes = b"NEW_CANDIDATE"
        installed = self.tmp / "strata"
        candidate = self.tmp / "strata.cand"
        installed.write_bytes(orig_bytes)
        candidate.write_bytes(cand_bytes)

        now = cg.utc_now()
        sha8 = git(repo, "rev-parse", "HEAD")[:8]
        colliding_tag = f"ckpt/{now.strftime('%Y%m%d')}-dup-slug-{sha8}"
        git(repo, "tag", "-a", colliding_tag, "-m", "pre-existing")

        canary_cmd = make_canary_cmd({
            "canary_sha256": "1234abcd" * 8,
            "a_eff": 0.8,
            "ms_per_step": 10.0,
            "residency_pct": 99.0,
            "tps": 50.0,
        })
        res = self._run_cli(
            "--mode", "gpu-boundary",
            "--repo-root", str(repo),
            "--slug", "dup-slug",
            "--binary", str(installed),
            "--candidate", str(candidate),
            "--canary-cmd", canary_cmd,
        )
        self.assertEqual(res.returncode, 2, msg=res.stdout + res.stderr)
        self.assertEqual(installed.read_bytes(), orig_bytes)
        self.assertFalse(pathlib.Path(str(installed) + ".ckpt-bak").exists())

    def test_r2_f3_invalid_backup_suffix_rejected_before_touching_binary(self) -> None:
        repo = make_repo(self.tmp)
        orig_bytes = b"ORIG_KEEP"
        cand_bytes = b"CAND_NEW"
        installed = self.tmp / "strata"
        candidate = self.tmp / "strata.cand"
        installed.write_bytes(orig_bytes)
        candidate.write_bytes(cand_bytes)
        canary_cmd = make_canary_cmd({
            "canary_sha256": "1234abcd" * 8,
            "a_eff": 0.8,
            "ms_per_step": 10.0,
            "residency_pct": 99.0,
            "tps": 50.0,
        })
        for bad_suffix in ("", "   ", "/bad", "../escape", "sub/bak"):
            with self.subTest(backup_suffix=bad_suffix):
                res = self._run_cli(
                    "--mode", "gpu-boundary",
                    "--repo-root", str(repo),
                    "--slug", "bad-bak",
                    "--binary", str(installed),
                    "--candidate", str(candidate),
                    "--backup-suffix", bad_suffix,
                    "--canary-cmd", canary_cmd,
                )
                self.assertEqual(res.returncode, 2, msg=f"{bad_suffix!r}: {res.stderr}")
                self.assertEqual(installed.read_bytes(), orig_bytes)

    def test_r2_f3_exception_mid_canary_auto_rollbacks(self) -> None:
        repo = make_repo(self.tmp)
        orig_bytes = b"ORIG_EXACT_FOR_EXC"
        cand_bytes = b"CAND_DURING_EXC"
        installed = self.tmp / "strata"
        candidate = self.tmp / "strata.cand"
        installed.write_bytes(orig_bytes)
        installed.chmod(0o755)
        candidate.write_bytes(cand_bytes)
        orig_sha = sha256_bytes(orig_bytes)

        ok_canary = make_canary_cmd({
            "canary_sha256": "a" * 64,
            "a_eff": 0.8,
            "ms_per_step": 10.0,
            "residency_pct": 99.0,
            "tps": 50.0,
        })
        args = cg.build_parser().parse_args([
            "--mode", "gpu-boundary",
            "--repo-root", str(repo),
            "--slug", "exc-rb",
            "--binary", str(installed),
            "--candidate", str(candidate),
            "--canary-cmd", ok_canary,
        ])
        with mock.patch.object(cg, "parse_canary_telemetry", side_effect=RuntimeError("boom mid-canary")):
            rc = cg.run_gpu_boundary_mode(args)
        self.assertEqual(rc, 1)
        bak_path = pathlib.Path(str(installed) + ".ckpt-bak")
        self.assertTrue(bak_path.is_file(), "swap backup must exist proving swap happened before exception")
        self.assertEqual(bak_path.read_bytes(), orig_bytes)
        self.assertEqual(installed.read_bytes(), orig_bytes)
        self.assertEqual(sha256_bytes(installed.read_bytes()), orig_sha)
        self.assertEqual(stat.S_IMODE(installed.stat().st_mode), 0o755)
        self.assertEqual(list_ckpt_tags(repo), [])

    def test_r2_f3_allow_dirty_refuses_live_gpu_swap(self) -> None:
        repo = make_repo(self.tmp)
        (repo / "dirty.txt").write_text("dirty\n", encoding="utf-8")
        orig_bytes = b"LIVE_ORIG"
        cand_bytes = b"LIVE_CAND"
        installed = self.tmp / "strata"
        candidate = self.tmp / "strata.cand"
        installed.write_bytes(orig_bytes)
        candidate.write_bytes(cand_bytes)
        canary_cmd = make_canary_cmd({
            "canary_sha256": "abcd1234" * 8,
            "a_eff": 0.8,
            "ms_per_step": 10.0,
            "residency_pct": 99.0,
            "tps": 50.0,
        })
        res = self._run_cli(
            "--mode", "gpu-boundary",
            "--repo-root", str(repo),
            "--slug", "dirty-live",
            "--allow-dirty",
            "--binary", str(installed),
            "--candidate", str(candidate),
            "--canary-cmd", canary_cmd,
        )
        self.assertEqual(res.returncode, 2, msg=res.stdout + res.stderr)
        self.assertEqual(installed.read_bytes(), orig_bytes)
        self.assertEqual(list_ckpt_tags(repo), [])

    # --- R2 Finding 4 [P1]: --prior-manifest & --expected-canary-sha256 fail-closed ---
    def test_r2_f4_prior_manifest_and_empty_sha_fail_closed(self) -> None:
        repo = make_repo(self.tmp)
        installed = self.tmp / "strata"
        candidate = self.tmp / "strata.cand"
        installed.write_bytes(b"ORIG")
        candidate.write_bytes(b"CAND")
        canary_cmd = make_canary_cmd({
            "canary_sha256": "abcd1234" * 8,
            "a_eff": 0.8,
            "ms_per_step": 10.0,
            "residency_pct": 99.0,
            "tps": 50.0,
        })

        def write_signed_manifest(name: str, doc: dict) -> pathlib.Path:
            p = self.tmp / name
            d = dict(doc)
            d["manifest_sha256"] = cg.compute_manifest_digest(d)
            p.write_text(json.dumps(d, allow_nan=False), encoding="utf-8")
            return p

        base_git = {"super_sha": git(repo, "rev-parse", "HEAD"), "sha8": git(repo, "rev-parse", "HEAD")[:8]}
        base_doc = {
            "schema_version": cg.SCHEMA_VERSION,
            "utc_timestamp": "2026-12-28T12:00:00Z",
            "git": base_git,
            "policy": {},
        }

        # 1. CPU prior manifest -> rejected rc=2
        cpu_prior = write_signed_manifest("cpu_prior.json", {**base_doc, "mode": "cpu", "verdict": "PASS", "gpu_boundary": None})
        # 2. FAIL prior manifest -> rejected rc=2
        fail_prior = write_signed_manifest("fail_prior.json", {
            **base_doc, "mode": "gpu-boundary", "verdict": "FAIL",
            "gpu_boundary": {"candidate_telemetry": {"canary_sha256": "a" * 64, "a_eff": 0.8, "ms_per_step": 10.0, "residency_pct": 99.0, "tps": 50.0}},
        })
        # 3. Zero/negative baseline TPS -> rejected rc=2
        zero_tps_prior = write_signed_manifest("zero_tps.json", {
            **base_doc, "mode": "gpu-boundary", "verdict": "PASS",
            "gpu_boundary": {"candidate_telemetry": {"canary_sha256": "a" * 64, "a_eff": 0.8, "ms_per_step": 10.0, "residency_pct": 99.0, "tps": 0.0}},
        })
        neg_ms_prior = write_signed_manifest("neg_ms.json", {
            **base_doc, "mode": "gpu-boundary", "verdict": "PASS",
            "gpu_boundary": {"candidate_telemetry": {"canary_sha256": "a" * 64, "a_eff": 0.8, "ms_per_step": -1.0, "residency_pct": 99.0, "tps": 50.0}},
        })

        for label, prior_path in (
            ("cpu", cpu_prior),
            ("fail", fail_prior),
            ("zero-tps", zero_tps_prior),
            ("neg-ms", neg_ms_prior),
        ):
            with self.subTest(prior=label):
                res = self._run_cli(
                    "--mode", "gpu-boundary",
                    "--repo-root", str(repo),
                    "--slug", f"prior-{label}",
                    "--binary", str(installed),
                    "--candidate", str(candidate),
                    "--prior-manifest", str(prior_path),
                    "--canary-cmd", canary_cmd,
                )
                self.assertEqual(res.returncode, 2, msg=f"{label}: {res.stdout}\n{res.stderr}")
                self.assertEqual(installed.read_bytes(), b"ORIG")

        # 4. Empty --expected-canary-sha256 "" -> rejected rc=2
        for bad_exp in ("", "   "):
            with self.subTest(expected_sha=bad_exp):
                res = self._run_cli(
                    "--mode", "gpu-boundary",
                    "--repo-root", str(repo),
                    "--slug", "empty-exp",
                    "--binary", str(installed),
                    "--candidate", str(candidate),
                    "--expected-canary-sha256", bad_exp,
                    "--canary-cmd", canary_cmd,
                )
                self.assertEqual(res.returncode, 2, msg=res.stderr)
                self.assertEqual(installed.read_bytes(), b"ORIG")

        # 5. Empty candidate canary_sha256 -> FAIL + rollback
        empty_cand_cmd = make_canary_cmd({
            "canary_sha256": "",
            "a_eff": 0.8,
            "ms_per_step": 10.0,
            "residency_pct": 99.0,
            "tps": 50.0,
        })
        mdir_empty = self.tmp / "m_empty_sha"
        res_empty = self._run_cli(
            "--mode", "gpu-boundary",
            "--repo-root", str(repo),
            "--manifest-dir", str(mdir_empty),
            "--slug", "empty-cand",
            "--binary", str(installed),
            "--candidate", str(candidate),
            "--expected-canary-sha256", "abcd1234" * 8,
            "--canary-cmd", empty_cand_cmd,
        )
        self.assertEqual(res_empty.returncode, 1, msg=res_empty.stdout + res_empty.stderr)
        self.assertEqual(installed.read_bytes(), b"ORIG")
        self.assertEqual(list_ckpt_tags(repo), [])

    # --- R2 Finding 5 [P1]: node3 build caps, atomic manifest write, annotated tag verify ---
    def test_r2_f5_hardened_build_caps(self) -> None:
        # --parallel 8, --parallel without count, bare ninja/make/cmake --build, quoted -j, env vars
        bad_cmds = [
            "cmake --build build --parallel 8",
            "cmake --build build --parallel=8",
            "cmake --build build --parallel",
            "cmake --build build",
            "ninja",
            "make",
            'make "-j" "8"',
            "CMAKE_BUILD_PARALLEL_LEVEL=16 cmake --build build -j4",
            "MAKEFLAGS=-j8 make -j4",
            "env CMAKE_BUILD_PARALLEL_LEVEL=8 cmake --build build",
            "bash -c 'ninja'",
            "make -j$(nproc)",
        ]
        for cmd in bad_cmds:
            with self.subTest(cmd=cmd):
                with self.assertRaises(ValueError):
                    cg.check_build_jobs_cap(cmd, max_jobs=4, env={})

        # Valid capped commands pass
        good_cmds = [
            "cmake --build build -j4",
            "cmake --build build --parallel 4",
            "cmake --build build --parallel=2",
            "ninja -j4",
            "make -j 4",
            "CMAKE_BUILD_PARALLEL_LEVEL=4 cmake --build build",
        ]
        for cmd in good_cmds:
            with self.subTest(good_cmd=cmd):
                cg.check_build_jobs_cap(cmd, max_jobs=4, env={})

        # Env var caps
        with self.assertRaises(ValueError):
            cg.check_build_jobs_cap("cmake --build build -j4", max_jobs=4, env={"CMAKE_BUILD_PARALLEL_LEVEL": "16"})
        with self.assertRaises(ValueError):
            cg.check_build_jobs_cap("make -j4", max_jobs=4, env={"MAKEFLAGS": "-j8"})

        # CLI flag bypass rejected on node3
        with self.assertRaises(ValueError):
            cg.prepare_build_command("make -j4", host="node3", max_jobs=8, memory_max="16G", nice_level=19, systemd_wrap="auto")
        with self.assertRaises(ValueError):
            cg.prepare_build_command("make -j4", host="node3", max_jobs=4, memory_max="32G", nice_level=19, systemd_wrap="auto")
        with self.assertRaises(ValueError):
            cg.prepare_build_command("make -j4", host="node3", max_jobs=4, memory_max="16G", nice_level=10, systemd_wrap="auto")

    def test_r2_f5_atomic_manifest_write_and_annotated_tag_verify(self) -> None:
        repo = make_repo(self.tmp)
        custom_mdir = self.tmp / "custom_manifests"
        replace_calls: list[tuple[str, str]] = []
        real_replace = cg.os.replace

        def spy_replace(src: str, dst: str) -> None:
            replace_calls.append((str(src), str(dst)))
            real_replace(src, dst)

        with mock.patch.object(cg.os, "replace", side_effect=spy_replace):
            doc = {
                "schema_version": cg.SCHEMA_VERSION,
                "mode": "cpu",
                "utc_timestamp": "2026-12-28T12:00:00Z",
                "git": {"repo_root": str(repo), "super_sha": git(repo, "rev-parse", "HEAD")},
                "policy": {},
                "verdict": "PASS",
                "tag": None,
            }
            mpath = cg.write_immutable_manifest(custom_mdir, "20261228T120000Z-deadbeef", doc)

        self.assertEqual(len(replace_calls), 1)
        self.assertTrue(replace_calls[0][1].endswith("manifest.json"))
        self.assertEqual(stat.S_IMODE(mpath.stat().st_mode), 0o444)
        self.assertEqual(list(mpath.parent.glob(".manifest.*.tmp")), [])

        # Lightweight tag MUST be rejected by --verify-manifest
        lw_tag = "ckpt/20261228-lw-test"
        git(repo, "tag", lw_tag)
        self.assertEqual(git(repo, "cat-file", "-t", lw_tag), "commit")
        lw_mdir = self.tmp / "lw_manifests"
        lw_mpath = cg.write_immutable_manifest(
            lw_mdir,
            "20261228T120001Z-deadbeef",
            {
                "schema_version": cg.SCHEMA_VERSION,
                "mode": "cpu",
                "utc_timestamp": "2026-12-28T12:00:01Z",
                "git": {"repo_root": str(repo), "super_sha": git(repo, "rev-parse", "HEAD")},
                "policy": {},
                "verdict": "PASS",
                "tag": lw_tag,
            },
        )
        v_lw = self._run_cli("--verify-manifest", str(lw_mpath))
        self.assertEqual(v_lw.returncode, 1)
        self.assertIn("expected annotated 'tag'", v_lw.stderr)

        # Annotated tag in custom --manifest-dir resolves repo_root from metadata without --repo-root
        ann_tag = "ckpt/20261228-ann-test"
        git(repo, "tag", "-a", ann_tag, "-m", "annotated ok")
        ann_mpath = cg.write_immutable_manifest(
            lw_mdir,
            "20261228T120002Z-deadbeef",
            {
                "schema_version": cg.SCHEMA_VERSION,
                "mode": "cpu",
                "utc_timestamp": "2026-12-28T12:00:02Z",
                "git": {"repo_root": str(repo), "super_sha": git(repo, "rev-parse", "HEAD")},
                "policy": {},
                "verdict": "PASS",
                "tag": ann_tag,
            },
        )
        v_ann = self._run_cli("--verify-manifest", str(ann_mpath))
        self.assertEqual(v_ann.returncode, 0, msg=v_ann.stdout + v_ann.stderr)

        # Unresolvable repo for tag verification fails closed (never silently skips)
        orphan_mpath = cg.write_immutable_manifest(
            self.tmp / "orphan_manifests",
            "20261228T120003Z-deadbeef",
            {
                "schema_version": cg.SCHEMA_VERSION,
                "mode": "cpu",
                "utc_timestamp": "2026-12-28T12:00:03Z",
                "git": {"super_sha": git(repo, "rev-parse", "HEAD")},
                "policy": {},
                "verdict": "PASS",
                "tag": ann_tag,
            },
        )
        v_rc, v_msgs = cg.verify_manifest_file(orphan_mpath, repo_root=self.tmp / "nonexistent_repo")
        self.assertEqual(v_rc, 1)
        self.assertTrue(any("cannot locate git repository" in m for m in v_msgs))


if __name__ == "__main__":
    unittest.main()
