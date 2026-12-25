// tools/amd_audit/gfx1151_uma_probe.cpp
// Standalone UMA / O_DIRECT / hipHostRegisterMapped / VMM probe for AMD Strix Halo (gfx1151).
//
// Staged for a PAUSED / EXCLUSIVE GPU window (card id:ad9e21).
// NEVER run this probe while a serving engine (e.g. :8086) is resident.
//
// Build (on node with ROCm HIP toolchain; does not touch the GPU):
//   hipcc --rocm-path="$ROCM_PATH" -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ --offload-arch=gfx1151 \
//         tools/amd_audit/gfx1151_uma_probe.cpp -o gfx1151_uma_probe
//
// Safe dry-run check (zero GPU calls):
//   ./gfx1151_uma_probe --dry-run
//
// Exclusive-window run (ext4 NVMe scratch, NEVER tmpfs):
//   ./gfx1151_uma_probe --i-drained-gpu --dir "$HOME/.cache/gfx1151_uma_probe" --size-mib 256
//
// Read-only existing GGUF/slab mode (never modifies or removes --file):
//   ./gfx1151_uma_probe --i-drained-gpu --file /path/to/shard.gguf --size-mib 256

#if !defined(__linux__)
#include <cstdio>
int main() {
    std::fprintf(stderr, "gfx1151_uma_probe: Linux only\n");
    return 0;
}
#else

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/magic.h>
#include <netinet/in.h>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#define PROBE_HAS_HIP 1
#else
#define PROBE_HAS_HIP 0
#endif

namespace {

constexpr uint64_t kAlign = 4096;
constexpr uint64_t kMiB = 1ull << 20;

struct Options {
    std::string dir;
    std::string ro_file;
    uint64_t size_mib = 256;
    uint64_t pin_mib = 64;
    uint64_t pageable_mib = 0;
    int check_port = 8086;
    bool drained = false;
    bool dry_run = false;
    bool allow_tmpfs = false;
    bool probe_map_cap = false;
};

void usage(const char* argv0) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --dry-run                Validate path/fs/RLIMIT_MEMLOCK/port guard with ZERO GPU calls\n"
        "  --i-drained-gpu          Required to execute any HIP/GPU probe (window must be drained)\n"
        "  --dir PATH               Scratch dir on ext4 NVMe (default: $HOME/.cache/gfx1151_uma_probe)\n"
        "  --file PATH              Read-only existing file/GGUF slab (never modified/removed)\n"
        "  --size-mib N             Payload size to read/evict in MiB (default: 256)\n"
        "  --pin-mib N              Buffer size for hipHostRegisterMapped probe in MiB (default: 64)\n"
        "  --pageable-mib N         If >0, test pageable vs non-coherent staged hipMemcpy (default: 0)\n"
        "  --check-port N           Refuse GPU run if 127.0.0.1:N accepts TCP (default: 8086; 0=skip)\n"
        "  --allow-tmpfs            Override tmpfs/ramfs refusal (NOT recommended)\n"
        "  --probe-map-cap          Probe simultaneous HIP VMM mapping cap (up to 1050 x 4 KiB)\n"
        "  --help                   Show this help\n",
        argv0);
}

std::string default_dir() {
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0')
        return std::string(home) + "/.cache/gfx1151_uma_probe";
    return {};
}

const char* fs_type_name(unsigned long f_type) {
    switch (f_type) {
        case TMPFS_MAGIC: return "tmpfs";
        case RAMFS_MAGIC: return "ramfs";
        case EXT4_SUPER_MAGIC: return "ext4";
        case BTRFS_SUPER_MAGIC: return "btrfs";
        case 0x58465342ul: return "xfs";
        case 0x6969: return "nfs";
        default: return "other";
    }
}

bool is_memory_fs(unsigned long f_type) {
    return f_type == TMPFS_MAGIC || f_type == RAMFS_MAGIC;
}

bool port_listening(int port) {
    if (port <= 0) return false;
    {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd >= 0) {
            struct sockaddr_in sa{};
            sa.sin_family = AF_INET;
            sa.sin_port = htons((uint16_t) port);
            sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            const int rc = ::connect(fd, (struct sockaddr*) &sa, sizeof sa);
            ::close(fd);
            if (rc == 0) return true;
        }
    }
    {
        const int fd = ::socket(AF_INET6, SOCK_STREAM, 0);
        if (fd >= 0) {
            struct sockaddr_in6 sa6{};
            sa6.sin6_family = AF_INET6;
            sa6.sin6_port = htons((uint16_t) port);
            sa6.sin6_addr = in6addr_loopback;
            const int rc = ::connect(fd, (struct sockaddr*) &sa6, sizeof sa6);
            ::close(fd);
            if (rc == 0) return true;
        }
    }
    return false;
}

bool proc_net_has_listen(const char* proc_path, unsigned port, bool& opened) {
    std::FILE* f = std::fopen(proc_path, "r");
    if (f == nullptr) {
        opened = false;
        return false;
    }
    opened = true;
    char line[512];
    bool found = false;
    (void) std::fgets(line, sizeof line, f);  // header
    while (std::fgets(line, sizeof line, f) != nullptr) {
        char local[128]{};
        char rem[128]{};
        unsigned state = 0;
        if (std::sscanf(line, "%*d: %127s %127s %x", local, rem, &state) != 3) continue;
        if (state != 0x0Au) continue;  // 0A == TCP_LISTEN
        const char* colon = std::strrchr(local, ':');
        if (colon == nullptr) continue;
        unsigned local_port = 0;
        if (std::sscanf(colon + 1, "%x", &local_port) == 1 && local_port == port) {
            found = true;
            break;
        }
    }
    std::fclose(f);
    return found;
}

bool any_non_loopback_port_listening(int port) {
    // Check both /proc/net/tcp (IPv4) and /proc/net/tcp6 (IPv6) for wildcard/LAN/loopback listeners.
    if (port <= 0) return false;
    bool opened4 = false, opened6 = false;
    const bool found4 = proc_net_has_listen("/proc/net/tcp", (unsigned) port, opened4);
    const bool found6 = proc_net_has_listen("/proc/net/tcp6", (unsigned) port, opened6);
    if (found4 || found6) return true;
    return port_listening(port);
}

std::string existing_ancestor_for_statfs(const std::string& path) {
    std::string cur = path;
    while (cur.size() > 1 && cur.back() == '/') cur.pop_back();
    if (cur.empty()) return ".";
    struct stat st{};
    while (!cur.empty()) {
        if (::stat(cur.c_str(), &st) == 0) return cur;
        if (cur == "/") break;
        const size_t slash = cur.find_last_of('/');
        if (slash == std::string::npos) return ".";
        cur = (slash == 0) ? "/" : cur.substr(0, slash);
    }
    return "/";
}

uint64_t fnv1a64(const uint8_t* p, uint64_t n, uint64_t seed = 1469598103934665603ull) {
    uint64_t h = seed;
    for (uint64_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

uint64_t mem_available_kib() {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) return 0;
    char line[256];
    uint64_t kb = 0;
    while (std::fgets(line, sizeof line, f) != nullptr) {
        unsigned long long v = 0;
        if (std::sscanf(line, "MemAvailable: %llu kB", &v) == 1) {
            kb = (uint64_t) v;
            break;
        }
    }
    std::fclose(f);
    return kb;
}

bool ensure_dir(const std::string& path) {
    if (path.empty()) return false;
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' && cur.size() > 1) {
            (void) ::mkdir(cur.c_str(), 0755);
        }
    }
    if (::mkdir(path.c_str(), 0755) != 0 && errno != EEXIST) return false;
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

long count_resident_pages(const std::string& path, uint64_t length) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    void* m = ::mmap(nullptr, (size_t) length, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) {
        ::close(fd);
        return -1;
    }
    const size_t npages = (size_t) ((length + kAlign - 1) / kAlign);
    std::vector<unsigned char> vec(npages, 0);
    long resident = -1;
    if (::mincore(m, (size_t) length, vec.data()) == 0) {
        resident = 0;
        for (unsigned char b : vec) resident += (b & 1);
    }
    ::munmap(m, (size_t) length);
    ::close(fd);
    return resident;
}

bool pread_all(int fd, uint8_t* dst, uint64_t n, uint64_t off, int& out_errno) {
    uint64_t got_total = 0;
    while (got_total < n) {
        const uint64_t step = (n - got_total) > (8ull << 20) ? (8ull << 20) : (n - got_total);
        const ssize_t got = ::pread(fd, dst + got_total, (size_t) step, (off_t) (off + got_total));
        if (got > 0) {
            got_total += (uint64_t) got;
            continue;
        }
        if (got < 0 && errno == EINTR) continue;
        out_errno = got < 0 ? errno : EIO;
        return false;
    }
    out_errno = 0;
    return true;
}

// Always munmap() BEFORE posix_fadvise(POSIX_FADV_DONTNEED) so Linux drops clean file pages.
bool drop_file_pages_munmap_first(void* mapping, uint64_t map_len, int fd, uint64_t off, uint64_t len,
                                  int& fadvise_err) {
    if (mapping != nullptr && mapping != MAP_FAILED && map_len > 0) {
        (void) ::munmap(mapping, (size_t) map_len);
    }
    const uint64_t aligned_s = (off + kAlign - 1) & ~(kAlign - 1);
    const uint64_t aligned_e = (off + len) & ~(kAlign - 1);
    if (aligned_e <= aligned_s) {
        fadvise_err = 0;
        return true;
    }
    const int rc = ::posix_fadvise(fd, (off_t) aligned_s, (off_t) (aligned_e - aligned_s), POSIX_FADV_DONTNEED);
    fadvise_err = rc;
    return rc == 0;
}

bool parse_args(int argc, char** argv, Options& opt) {
    opt.dir = default_dir();
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (std::strcmp(a, "--help") == 0) {
            usage(argv[0]);
            std::exit(0);
        } else if (std::strcmp(a, "--dry-run") == 0) {
            opt.dry_run = true;
        } else if (std::strcmp(a, "--i-drained-gpu") == 0) {
            opt.drained = true;
        } else if (std::strcmp(a, "--allow-tmpfs") == 0) {
            opt.allow_tmpfs = true;
        } else if (std::strcmp(a, "--probe-map-cap") == 0) {
            opt.probe_map_cap = true;
        } else if (std::strcmp(a, "--dir") == 0) {
            const char* v = need_val(a);
            if (!v) return false;
            opt.dir = v;
        } else if (std::strcmp(a, "--file") == 0) {
            const char* v = need_val(a);
            if (!v) return false;
            opt.ro_file = v;
        } else if (std::strcmp(a, "--size-mib") == 0) {
            const char* v = need_val(a);
            if (!v) return false;
            opt.size_mib = (uint64_t) std::strtoull(v, nullptr, 10);
        } else if (std::strcmp(a, "--pin-mib") == 0) {
            const char* v = need_val(a);
            if (!v) return false;
            opt.pin_mib = (uint64_t) std::strtoull(v, nullptr, 10);
        } else if (std::strcmp(a, "--pageable-mib") == 0) {
            const char* v = need_val(a);
            if (!v) return false;
            opt.pageable_mib = (uint64_t) std::strtoull(v, nullptr, 10);
        } else if (std::strcmp(a, "--check-port") == 0) {
            const char* v = need_val(a);
            if (!v) return false;
            opt.check_port = std::atoi(v);
        } else {
            std::fprintf(stderr, "unknown option: %s\n", a);
            return false;
        }
    }
    if (opt.size_mib == 0 || opt.pin_mib == 0) {
        std::fprintf(stderr, "size-mib and pin-mib must be > 0\n");
        return false;
    }
    return true;
}

bool create_probe_file(const std::string& path, uint64_t bytes) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    std::vector<uint8_t> blk(kMiB);
    uint64_t seed = 0x9e3779b97f4a7c15ull;
    for (uint64_t i = 0; i < blk.size(); ++i) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        blk[(size_t) i] = (uint8_t) (seed >> 40);
    }
    uint64_t written = 0;
    while (written < bytes) {
        const uint64_t step = (bytes - written) < blk.size() ? (bytes - written) : blk.size();
        const ssize_t w = ::write(fd, blk.data(), (size_t) step);
        if (w <= 0) {
            ::close(fd);
            return false;
        }
        written += (uint64_t) w;
    }
    (void) ::fsync(fd);
    ::close(fd);
    return true;
}

void run_eviction_probe(const std::string& path, uint64_t bytes) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        std::printf("RESULT test=munmap_fadvise ok=false errno=%d\n", errno);
        return;
    }
    // 1. Ensure pages are faulted in via mmap.
    void* m = ::mmap(nullptr, (size_t) bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) {
        const int e = errno;
        ::close(fd);
        std::printf("RESULT test=munmap_fadvise ok=false mmap_errno=%d\n", e);
        return;
    }
    volatile uint8_t sink = 0;
    for (uint64_t off = 0; off < bytes; off += kAlign) sink ^= ((const uint8_t*) m)[off];
    (void) sink;

    const long pages_before = count_resident_pages(path, bytes);
    // 2. munmap BEFORE posix_fadvise(POSIX_FADV_DONTNEED).
    int fadv_err = 0;
    const bool drop_ok = drop_file_pages_munmap_first(m, bytes, fd, 0, bytes, fadv_err);
    ::close(fd);
    const long pages_after = count_resident_pages(path, bytes);
    std::printf("RESULT test=munmap_fadvise ok=%s fadvise_err=%d pages_total=%llu pages_before=%ld pages_after=%ld\n",
                drop_ok ? "true" : "false", fadv_err, (unsigned long long) (bytes / kAlign),
                pages_before, pages_after);
}

void run_odirect_and_register_probe(const std::string& path, uint64_t read_bytes, uint64_t pin_bytes) {
    const uint64_t len = read_bytes < pin_bytes ? read_bytes : pin_bytes;

    // Buffered reference hash + cold-evict.
    uint8_t* ref_buf = nullptr;
    if (::posix_memalign((void**) &ref_buf, kAlign, (size_t) len) != 0) {
        std::printf("RESULT test=odirect_baseline ok=false err=memalign\n");
        return;
    }
    int bfd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    int berr = 0;
    if (bfd < 0 || !pread_all(bfd, ref_buf, len, 0, berr)) {
        std::printf("RESULT test=odirect_baseline ok=false buffered_errno=%d\n", bfd < 0 ? errno : berr);
        if (bfd >= 0) ::close(bfd);
        std::free(ref_buf);
        return;
    }
    const uint64_t ref_hash = fnv1a64(ref_buf, len);
    (void) ::posix_fadvise(bfd, 0, (off_t) len, POSIX_FADV_DONTNEED);
    ::close(bfd);

    // (a) Unregistered O_DIRECT baseline.
    uint8_t* dir_buf = nullptr;
    if (::posix_memalign((void**) &dir_buf, kAlign, (size_t) len) != 0) {
        std::free(ref_buf);
        std::printf("RESULT test=odirect_unregistered ok=false err=memalign\n");
        return;
    }
    const int dfd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (dfd < 0) {
        std::printf("RESULT test=odirect_unregistered ok=false open_errno=%d msg=\"%s\"\n",
                    errno, std::strerror(errno));
        std::free(dir_buf);
        std::free(ref_buf);
        return;
    }
    int derr = 0;
    const auto t0 = std::chrono::steady_clock::now();
    const bool dok = pread_all(dfd, dir_buf, len, 0, derr);
    const double dsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const uint64_t dhash = dok ? fnv1a64(dir_buf, len) : 0;
    const long d_cached = count_resident_pages(path, len);
    std::printf("RESULT test=odirect_unregistered ok=%s errno=%d hash_match=%s secs=%.4f gib_s=%.2f pages_after=%ld\n",
                dok ? "true" : "false", derr, (dok && dhash == ref_hash) ? "true" : "false",
                dsec, dsec > 0 ? ((double) len / (double) (1ull << 30)) / dsec : 0.0, d_cached);
    std::free(dir_buf);

#if PROBE_HAS_HIP
    // (b) O_DIRECT straight into hipHostRegister(Portable|Mapped) buffer (untouched pages first).
    uint8_t* reg_buf = nullptr;
    if (::posix_memalign((void**) &reg_buf, kAlign, (size_t) len) != 0) {
        ::close(dfd);
        std::free(ref_buf);
        std::printf("RESULT test=odirect_hipHostRegisterMapped ok=false err=memalign\n");
        return;
    }
    const hipError_t reg_err = hipHostRegister(reg_buf, (size_t) len,
                                               hipHostRegisterPortable | hipHostRegisterMapped);
    void* dev_alias = nullptr;
    hipError_t alias_err = hipSuccess;
    if (reg_err == hipSuccess) {
        alias_err = hipHostGetDevicePointer(&dev_alias, reg_buf, 0);
        int rerr = 0;
        const auto rt0 = std::chrono::steady_clock::now();
        const bool rok = pread_all(dfd, reg_buf, len, 0, rerr);
        const double rsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - rt0).count();
        const uint64_t rhash = rok ? fnv1a64(reg_buf, len) : 0;
        const long r_cached = count_resident_pages(path, len);
        std::printf("RESULT test=odirect_hipHostRegisterMapped reg_err=%d alias_err=%d dev_alias=%p "
                    "ok=%s errno=%d hash_match=%s secs=%.4f gib_s=%.2f pages_after=%ld\n",
                    (int) reg_err, (int) alias_err, dev_alias, rok ? "true" : "false", rerr,
                    (rok && rhash == ref_hash) ? "true" : "false",
                    rsec, rsec > 0 ? ((double) len / (double) (1ull << 30)) / rsec : 0.0, r_cached);
        // Check mlock side-by-side against RLIMIT_MEMLOCK.
        const hipError_t unreg_err = hipHostUnregister(reg_buf);
        if (unreg_err != hipSuccess) (void) hipGetLastError();
    } else {
        (void) hipGetLastError();
        std::printf("RESULT test=odirect_hipHostRegisterMapped reg_err=%d reg_msg=\"%s\" ok=false\n",
                    (int) reg_err, hipGetErrorString(reg_err));
    }

    // (c) Verify mlock behavior on the same size (expected EPERM/ENOMEM if > RLIMIT_MEMLOCK).
    const int ml_rc = ::mlock(reg_buf, (size_t) len);
    const int ml_err = ml_rc == 0 ? 0 : errno;
    if (ml_rc == 0) (void) ::munlock(reg_buf, (size_t) len);
    std::printf("RESULT test=mlock_compare bytes=%llu ok=%s errno=%d msg=\"%s\"\n",
                (unsigned long long) len, ml_rc == 0 ? "true" : "false", ml_err,
                ml_err ? std::strerror(ml_err) : "ok");

    std::free(reg_buf);
#else
    (void) dhash;
    std::printf("RESULT test=odirect_hipHostRegisterMapped skipped=no_hip\n");
#endif
    ::close(dfd);
    std::free(ref_buf);
}

#if PROBE_HAS_HIP
void run_vmm_probe(bool probe_map_cap) {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        std::printf("RESULT test=hip_vmm ok=false err=hipGetDevice\n");
        return;
    }
    int supported = 0;
    const hipError_t sup_e =
        hipDeviceGetAttribute(&supported, hipDeviceAttributeVirtualMemoryManagementSupported, dev);
    if (sup_e != hipSuccess) (void) hipGetLastError();
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = dev;
    size_t gran_min = 0, gran_rec = 0;
    const hipError_t gmin_e = hipMemGetAllocationGranularity(&gran_min, &prop, hipMemAllocationGranularityMinimum);
    const hipError_t grec_e = hipMemGetAllocationGranularity(&gran_rec, &prop, hipMemAllocationGranularityRecommended);
    std::printf("RESULT test=hip_vmm_attr supported=%d gmin_err=%d gran_min=%zu grec_err=%d gran_rec=%zu\n",
                supported, (int) gmin_e, gran_min, (int) grec_e, gran_rec);
    if (!supported || gmin_e != hipSuccess || gran_min == 0) return;

    const size_t chunk = (16ull << 20);
    const size_t sz = ((chunk + gran_min - 1) / gran_min) * gran_min;
    void* va = nullptr;
    hipMemGenericAllocationHandle_t h = nullptr;
    if (hipMemAddressReserve(&va, sz, sz, nullptr, 0) != hipSuccess) {
        std::printf("RESULT test=hip_vmm_cycle ok=false step=reserve\n");
        return;
    }
    if (hipMemCreate(&h, sz, &prop, 0) != hipSuccess) {
        (void) hipMemAddressFree(va, sz);
        std::printf("RESULT test=hip_vmm_cycle ok=false step=create\n");
        return;
    }
    hipMemAccessDesc desc{};
    desc.location.type = hipMemLocationTypeDevice;
    desc.location.id = dev;
    desc.flags = hipMemAccessFlagsProtReadWrite;
    const bool ok_map = hipMemMap(va, sz, 0, h, 0) == hipSuccess &&
                        hipMemSetAccess(va, sz, &desc, 1) == hipSuccess &&
                        hipMemsetD8(va, 0xa5, sz) == hipSuccess &&
                        hipDeviceSynchronize() == hipSuccess;
    (void) hipMemUnmap(va, sz);
    const hipError_t rel_e = hipMemRelease(h);
    // Probe freed-handle refusal (bounded 5 s).
    bool refused = false;
    for (int i = 0; i < 50; ++i) {
        if (hipMemMap(va, sz, 0, h, 0) != hipSuccess) {
            (void) hipGetLastError();
            refused = true;
            break;
        }
        (void) hipMemUnmap(va, sz);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    (void) hipMemAddressFree(va, sz);
    std::printf("RESULT test=hip_vmm_cycle ok=%s chunk_bytes=%zu release_err=%d freed_handle_refused=%s\n",
                ok_map ? "true" : "false", sz, (int) rel_e, refused ? "true" : "false");

    if (probe_map_cap) {
        constexpr int kMax = 1050;
        const size_t small = gran_min;
        void* base = nullptr;
        if (hipMemAddressReserve(&base, small * kMax, small, nullptr, 0) != hipSuccess) {
            std::printf("RESULT test=hip_vmm_map_cap ok=false step=reserve\n");
            return;
        }
        std::vector<hipMemGenericAllocationHandle_t> hs;
        hs.reserve(kMax);
        int mapped = 0;
        hipError_t fail_e = hipSuccess;
        for (int i = 0; i < kMax; ++i) {
            hipMemGenericAllocationHandle_t ch = nullptr;
            hipError_t e = hipMemCreate(&ch, small, &prop, 0);
            if (e != hipSuccess) { fail_e = e; break; }
            e = hipMemMap((uint8_t*) base + (size_t) i * small, small, 0, ch, 0);
            if (e != hipSuccess) {
                fail_e = e;
                (void) hipMemRelease(ch);
                break;
            }
            hs.push_back(ch);
            ++mapped;
        }
        for (int i = 0; i < mapped; ++i) {
            (void) hipMemUnmap((uint8_t*) base + (size_t) i * small, small);
            (void) hipMemRelease(hs[(size_t) i]);
        }
        (void) hipMemAddressFree(base, small * kMax);
        (void) hipGetLastError();
        std::printf("RESULT test=hip_vmm_map_cap mapped=%d of=%d stop_err=%d gran=%zu\n",
                    mapped, kMax, (int) fail_e, small);
    }
}

void run_pageable_copy_probe(uint64_t mib) {
    const size_t bytes = (size_t) (mib * kMiB);
    std::vector<uint8_t> src(bytes, 0x3c);
    void* dst = nullptr;
    void* stage = nullptr;
    if (hipMalloc(&dst, bytes) != hipSuccess) {
        std::printf("RESULT test=pageable_copy ok=false step=hipMalloc\n");
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const hipError_t p_err = hipMemcpy(dst, src.data(), bytes, hipMemcpyHostToDevice);
    const hipError_t ps_err = hipDeviceSynchronize();
    const double p_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    constexpr size_t kStage = 8u << 20;
    double s_ms = -1.0;
    hipError_t s_err = hipSuccess;
    if (hipHostMalloc(&stage, kStage, hipHostMallocNonCoherent) == hipSuccess) {
        const auto st0 = std::chrono::steady_clock::now();
        for (size_t off = 0; off < bytes; off += kStage) {
            const size_t chunk = (bytes - off) < kStage ? (bytes - off) : kStage;
            std::memcpy(stage, src.data() + off, chunk);
            s_err = hipMemcpyAsync((uint8_t*) dst + off, stage, chunk, hipMemcpyHostToDevice, nullptr);
            if (s_err != hipSuccess) break;
            s_err = hipStreamSynchronize(nullptr);
            if (s_err != hipSuccess) break;
        }
        s_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st0).count();
        (void) hipHostFree(stage);
    } else {
        s_err = hipGetLastError();
    }
    (void) hipFree(dst);
    std::printf("RESULT test=pageable_copy mib=%llu direct_err=%d sync_err=%d direct_ms=%.2f "
                "staged_err=%d staged_ms=%.2f\n",
                (unsigned long long) mib, (int) p_err, (int) ps_err, p_ms, (int) s_err, s_ms);
}
#endif

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) {
        usage(argv[0]);
        return 2;
    }

    struct rlimit ml{};
    const bool have_rl = ::getrlimit(RLIMIT_MEMLOCK, &ml) == 0;
    const uint64_t avail_kib = mem_available_kib();

    std::string target_dir = opt.dir;
    bool using_existing = !opt.ro_file.empty();
    std::string target_path = opt.ro_file;
    std::string statfs_target;
    if (using_existing) {
        struct stat st{};
        if (::stat(target_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
            std::fprintf(stderr, "ERROR: --file %s is not a readable regular file\n", target_path.c_str());
            return 2;
        }
        const uint64_t max_mib = (uint64_t) st.st_size / kMiB;
        if (max_mib == 0) {
            std::fprintf(stderr, "ERROR: --file %s is smaller than 1 MiB\n", target_path.c_str());
            return 2;
        }
        if (opt.size_mib > max_mib) opt.size_mib = max_mib;
        statfs_target = target_path;
    } else {
        if (target_dir.empty()) {
            std::fprintf(stderr, "ERROR: empty scratch dir (pass --dir PATH)\n");
            return 2;
        }
        target_path = target_dir + "/uma_probe.bin";
        statfs_target = existing_ancestor_for_statfs(target_dir);
    }

    struct statfs sfs{};
    if (::statfs(statfs_target.c_str(), &sfs) != 0) {
        std::fprintf(stderr, "ERROR: statfs(%s) failed: %s\n", statfs_target.c_str(), std::strerror(errno));
        return 2;
    }
    const bool on_mem_fs = is_memory_fs((unsigned long) sfs.f_type);
    const bool port_busy = any_non_loopback_port_listening(opt.check_port);

    std::printf("ENV mode=%s fs=%s fs_magic=0x%lx on_mem_fs=%s rlimit_memlock_cur=%llu "
                "mem_avail_mib=%llu check_port=%d port_busy=%s has_hip=%d target_kind=%s size_mib=%llu\n",
                opt.dry_run ? "dry-run" : "live",
                fs_type_name((unsigned long) sfs.f_type),
                (unsigned long) sfs.f_type,
                on_mem_fs ? "true" : "false",
                have_rl ? (unsigned long long) ml.rlim_cur : 0ull,
                (unsigned long long) (avail_kib >> 10),
                opt.check_port,
                port_busy ? "true" : "false",
                PROBE_HAS_HIP,
                using_existing ? "ro-file" : "scratch",
                (unsigned long long) opt.size_mib);

    if (on_mem_fs && !opt.allow_tmpfs) {
        std::fprintf(stderr,
                     "REFUSED: %s resides on %s (memory filesystem); point --dir at an ext4 NVMe path "
                     "(e.g. $HOME/.cache/gfx1151_uma_probe) or pass --file to an existing GGUF shard.\n",
                     using_existing ? target_path.c_str() : target_dir.c_str(),
                     fs_type_name((unsigned long) sfs.f_type));
        return 3;
    }

    if (opt.dry_run) {
        std::printf("DRY_RUN ok (zero GPU calls executed)\n");
        return 0;
    }

    if (!opt.drained) {
        std::fprintf(stderr, "REFUSED: pass --i-drained-gpu only during a paused exclusive GPU window.\n");
        return 4;
    }
    if (port_busy) {
        std::fprintf(stderr,
                     "REFUSED: port %d is actively listening; pause/drain the serving engine before running.\n",
                     opt.check_port);
        return 5;
    }

#if PROBE_HAS_HIP
    int dev = 0;
    hipDeviceProp_t dp{};
    if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&dp, dev) == hipSuccess) {
        size_t free_b = 0, tot_b = 0;
        (void) hipMemGetInfo(&free_b, &tot_b);
        std::printf("GPU dev=%d arch=%s integrated=%d mem_free_mib=%llu mem_total_mib=%llu\n",
                    dev, dp.gcnArchName, dp.integrated,
                    (unsigned long long) (free_b >> 20), (unsigned long long) (tot_b >> 20));
    } else {
        std::fprintf(stderr, "ERROR: hipGetDevice/hipGetDeviceProperties failed\n");
        return 6;
    }
#endif

    const uint64_t bytes = opt.size_mib * kMiB;
    if (!using_existing) {
        if (!ensure_dir(target_dir)) {
            std::fprintf(stderr, "ERROR: cannot create scratch dir %s\n", target_dir.c_str());
            return 2;
        }
        if (!create_probe_file(target_path, bytes)) {
            std::fprintf(stderr, "ERROR: failed to create %s\n", target_path.c_str());
            return 7;
        }
    }

    run_eviction_probe(target_path, bytes);
    run_odirect_and_register_probe(target_path, bytes, opt.pin_mib * kMiB);

#if PROBE_HAS_HIP
    run_vmm_probe(opt.probe_map_cap);
    if (opt.pageable_mib > 0) run_pageable_copy_probe(opt.pageable_mib);
#endif

    if (!using_existing) (void) std::remove(target_path.c_str());
    return 0;
}

#endif  // __linux__
