#!/usr/bin/env python3
"""id:0b19bc r3: machine-check the GPU-ctest guard sweep.

The r2 sweep was claimed complete but a binary-level resweep found six BARE ctest registrations
whose imported device symbols the source-level DEV regex had never matched (cudaGetDeviceCount /
cudaHostRegister / hipHostRegister, plus engine paths pulled in transitively by linked libraries).
This audit closes that loop: it reads the ACTUAL registrations from <build>/CTestTestfile.cmake
(not from the author's memory of them), runs `nm -D --undefined-only` over every bare registration's
binary, and fails on any device-symbol import that is not covered by a per-registration exemption.

Exemption protocol (the only way a bare device-importing test may stay bare): the add_test(NAME <t>
...) statement in CMakeLists.txt carries a `STRATA-DEVTEST-EXEMPT:` marker comment directly above it
with a non-empty evidence clause (the r3 pattern: a strace -f capture beside the resident engine
showing the runtime path opens no /dev/kfd and no /dev/dri/render*, so the nm hits are
linker-retained strata_engine objects that never run). The marker itself is not evidence - the
evidence lives in the receipt the marker points to.

Dev-symbol set: the r2 sweep regex (cudaMalloc|hipMalloc|hipInit|hipSetDevice|hipMemcpy|hipMemset|
cudaMemset|cudaDeviceSynchronize|hipGraph|cudaMemcpy|hipMemGetInfo|hipMemCreate) PLUS the r3
additions the reviewer named - cudaGetDeviceCount, cudaHostRegister, hipHostRegister - and the
HIP-build spellings of the same runtime calls (HIP headers alias cuda* -> hip*, so the binaries
import hipGetDeviceCount, hipHostRegister, ...).

Exit 0 = sweep holds (every bare registration is CPU-clean or exempted); exit 1 = findings.
Usage: check_gpu_ctest_guard.py --build build-rc [--source CMakeLists.txt] [--testfile X]
"""
import argparse
import os
import re
import subprocess
import sys

# r2 regex + the three names the r3 review named + the HIP aliases of the same calls.
DEV = re.compile(
    r"(cuda|hip)(Malloc|Free|Memcpy|Memset|MemsetD8|MemGetInfo|MemCreate|MemMap|MemUnmap|"
    r"MemRelease|MemAddressReserve|MemAddressFree|MemSetAccess|MemGetAllocationGranularity|"
    r"HostMalloc|HostRegister|HostUnregister|GetDeviceCount|GetDevice|SetDevice|DeviceGet|"
    r"DeviceGetAttribute|DeviceGetPCIBusId|DeviceSynchronize|DeviceCanAccessPeer|"
    r"DeviceEnablePeerAccess|DeviceDisablePeerAccess|MemcpyPeer|HostGetDevicePointer|"
    r"Init|LaunchKernel|Graph|Stream|Event|MemGetInfo)")
# Pure error-string / version helpers do not touch the device at runtime; importing them is not
# contention. (This is the ONLY relaxation: everything else in DEV is a device call.)
DEV_ALLOW = re.compile(r"^(hip|cuda)(GetErrorString|GetLastError|DrvGetErrorName|"
                       r"GetVersion|RuntimeGetVersion|DriverGetVersion)$")
EXEMPT = "STRATA-DEVTEST-EXEMPT:"

CPU_SIDE = re.compile(r"\.(py|sh)$|(^|/)(cmake|bash|sh)$|python", re.I)


def registrations(testfile):
    """{name: command} from a generated CTestTestfile.cmake (add_test([=]NAME... [=]COMMAND...))."""
    src = open(testfile).read()
    out = {}
    for m in re.finditer(r"add_test\(\[=\[(.*?)\]=\] (.*?)\)\n", src):
        out[m.group(1)] = m.group(2)
    return out


def first_token(cmd):
    cmd = cmd.strip()
    tok = cmd.split('"')[1] if cmd.startswith('"') else cmd.split()[0]
    return tok


def nm_dev(binary, nm):
    """Undefined device symbols the binary imports (dynamic symbols - includes linked libs)."""
    r = subprocess.run([nm, "-D", "--undefined-only", binary], capture_output=True, text=True)
    if r.returncode != 0:
        return None, r.stderr.strip() or "nm exit %d" % r.returncode
    hits = set()
    for line in r.stdout.splitlines():
        name = line.split()[-1]
        name = re.sub(r"@[\w.]+$", "", name)
        if DEV.search(name) and not DEV_ALLOW.match(name):
            hits.add(name)
    return hits, None


def exempt_marker(source, tname):
    """Return the marker line if add_test(NAME <tname>) has a STRATA-DEVTEST-EXEMPT comment
    directly above it (contiguous comment block), else None."""
    lines = open(source).read().split("\n")
    for i, l in enumerate(lines):
        if re.search(r"add_test\(\s*NAME\s+%s(\s|\))" % re.escape(tname), l):
            j = i - 1
            marker = None
            while j >= 0 and lines[j].strip().startswith("#"):
                if EXEMPT in lines[j]:
                    marker = lines[j].strip()
                j -= 1
            return marker
    return "NO-REGISTRATION"  # registered in the build dir but not findable in CMakeLists


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True, help="ctest build dir (holds CTestTestfile.cmake)")
    ap.add_argument("--source", default=None, help="CMakeLists.txt (default <build>/../CMakeLists.txt)")
    ap.add_argument("--testfile", default=None, help="override CTestTestfile.cmake (audit teeth tests)")
    ap.add_argument("--nm", default="nm")
    args = ap.parse_args()

    source = args.source or os.path.join(os.path.dirname(os.path.abspath(args.build)), "CMakeLists.txt")
    testfile = args.testfile or os.path.join(args.build, "CTestTestfile.cmake")
    for p, what in ((source, "CMakeLists"), (testfile, "CTestTestfile")):
        if not os.path.exists(p):
            print("FAIL: %s not found: %s" % (what, p))
            return 1

    # index every executable in the build dir once
    bins = {}
    for root, _dirs, files in os.walk(args.build):
        for f in files:
            p = os.path.join(root, f)
            if f not in bins and os.access(p, os.X_OK) and not os.path.isdir(p):
                bins[f] = p

    guarded = bare_cpu = clean = exempted = 0
    findings = []
    for tname, cmd in sorted(registrations(testfile).items()):
        if "gpu_ctest_guard.py" in cmd:
            guarded += 1
            continue
        tok = first_token(cmd)
        base = tok.rsplit("/", 1)[-1]
        if CPU_SIDE.search(base) or "${" in tok:
            bare_cpu += 1          # scripts / cmake -P / generator-expression drivers: host-side
            continue
        binary = bins.get(base)
        if binary is None:
            findings.append((tname, "command binary %r not found under %s" % (base, args.build)))
            continue
        hits, err = nm_dev(binary, args.nm)
        if err:
            findings.append((tname, "nm failed on %s: %s" % (base, err)))
            continue
        if not hits:
            clean += 1
            continue
        marker = exempt_marker(source, tname)
        if marker == "NO-REGISTRATION":
            findings.append((tname, "bare, imports %d device symbols, no add_test(NAME %s) in %s"
                             % (len(hits), tname, source)))
        elif marker:
            exempted += 1
        else:
            findings.append((tname, "bare, %d device symbols (%s%s), no %s marker above its add_test"
                             % (len(hits), ",".join(sorted(hits)[:4]),
                                ",..." if len(hits) > 4 else "", EXEMPT)))

    print("check_gpu_ctest_guard: %d guarded, %d bare-CPU-clean, %d clean-bare, %d exempted, %d findings"
          % (guarded, bare_cpu, clean, exempted, len(findings)))
    for t, why in findings:
        print("  FINDING %-42s %s" % (t, why))
    if findings:
        return 1
    print("PASS: every bare ctest registration is device-clean or carries an evidenced exemption")
    return 0


if __name__ == "__main__":
    sys.exit(main())
