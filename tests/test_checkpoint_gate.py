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


if __name__ == "__main__":
    unittest.main()
