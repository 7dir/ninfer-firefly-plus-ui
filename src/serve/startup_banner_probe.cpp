#include "serve/startup_banner_probe.h"

#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>

namespace ninfer::serve::probe {

namespace {

// Extracts PRETTY_NAME from /etc/os-release (anchored to line start).
std::string os_pretty_name() {
    std::ifstream in("/etc/os-release");
    if (!in) { return "Linux"; }

    constexpr std::string_view key = "PRETTY_NAME=";
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind(key, 0) != 0) { continue; }
        std::string_view val(line);
        val.remove_prefix(key.size());
        if (val.size() >= 2 &&
            ((val.front() == '"' && val.back() == '"') ||
             (val.front() == '\'' && val.back() == '\''))) {
            val.remove_prefix(1);
            val.remove_suffix(1);
        }
        return val.empty() ? "Linux" : std::string(val);
    }
    return "Linux";
}

// Reads total physical host RAM from /proc/meminfo.
std::string host_ram_line() {
    std::ifstream in("/proc/meminfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("MemTotal:", 0) != 0) { continue; } // MemTotal is the first line
        std::istringstream ls(line);
        std::string label;
        double kib = 0.0;
        if (ls >> label >> kib) {
            return format_bytes(static_cast<std::size_t>(kib * 1024.0));
        }
        break;
    }
    return "n/a";
}

void* open_first_library(const char* const* names) {
    for (const char* const* name = names; *name != nullptr; ++name) {
        void* handle = dlopen(*name, RTLD_LAZY | RTLD_LOCAL);
        if (handle != nullptr) { return handle; }
    }
    return nullptr;
}

constexpr const char* const kCudartLibraryNames[] = {
    "libcudart.so.12",
    "libcudart.so.13",
    "libcudart.so",
    "/usr/local/cuda/lib64/libcudart.so.12",
    "/usr/local/cuda/lib64/libcudart.so",
    nullptr};

constexpr const char* const kDriverLibraryNames[] = {
    "libcuda.so.1",
    "libcuda.so",
    nullptr};

using cuda_version_fn = int (*)(int*);

// Queries a CUDA version integer (formatted as major * 1000 + minor * 10).
bool query_cuda_version(const char* const* library_names, const char* symbol, int* version) {
    void* handle = open_first_library(library_names);
    if (handle == nullptr) { return false; }
    const auto query = reinterpret_cast<cuda_version_fn>(dlsym(handle, symbol));
    if (query == nullptr) { return false; }   // хендл не закрываем — он либо cudart, либо уже не нужен
    return query(version) == 0;
}

// VRAM via NVML: no cuInit, no CUDA contexts, no side effects on engine state.
std::string device_vram_line() {
    using nvml_status = unsigned int; // NVML_SUCCESS == 0
    struct nvml_memory { unsigned long long total, free, used; };
    using init_fn     = nvml_status (*)();
    using shutdown_fn = nvml_status (*)();
    using count_fn    = nvml_status (*)(unsigned int*);
    using handle_fn   = nvml_status (*)(unsigned int, void**);
    using memory_fn   = nvml_status (*)(void*, nvml_memory*);

    // Keep the handle open for process lifetime (same policy as cudart).
    static void* handle = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (handle == nullptr) { return "n/a"; }

    const auto init     = reinterpret_cast<init_fn>(dlsym(handle, "nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<shutdown_fn>(dlsym(handle, "nvmlShutdown"));
    const auto count    = reinterpret_cast<count_fn>(dlsym(handle, "nvmlDeviceGetCount_v2"));
    const auto by_index = reinterpret_cast<handle_fn>(dlsym(handle, "nvmlDeviceGetHandleByIndex_v2"));
    const auto memory   = reinterpret_cast<memory_fn>(dlsym(handle, "nvmlDeviceGetMemoryInfo"));
    if (!init || !shutdown || !count || !by_index || !memory) { return "n/a"; }

    if (init() != 0) { return "n/a"; }
    unsigned int n = 0;
    std::ostringstream devices;
    bool any = false;
    if (count(&n) == 0) {
        for (unsigned int i = 0; i < n; ++i) {
            void* dev = nullptr;
            nvml_memory m{};
            if (by_index(i, &dev) != 0 || memory(dev, &m) != 0) { continue; }
            if (any) { devices << "; "; }
            devices << "dev" << i << ' '
                    << format_bytes(static_cast<std::size_t>(m.free)) << '/'
                    << format_bytes(static_cast<std::size_t>(m.total));
            any = true;
        }
    }
    shutdown();
    return any ? devices.str() : "n/a";
}

} // namespace

// --- public API ---------------------------------------------------------

std::string format_bytes(std::size_t bytes) {
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiB = 1024.0 * kMiB;
    std::ostringstream out;
    out << std::fixed << std::setprecision(2);
    if (static_cast<double>(bytes) >= kGiB) {
        out << static_cast<double>(bytes) / kGiB << " GiB";
    } else {
        out << static_cast<double>(bytes) / kMiB << " MiB";
    }
    return out.str();
}

std::string_view env_view(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr ? std::string_view(value) : std::string_view();
}

// Formats OS name, CUDA runtime version, and max driver-supported CUDA version.
std::string environment_line() {
    std::ostringstream out;
    out << os_pretty_name();

    int runtime_version = 0;
    if (query_cuda_version(kCudartLibraryNames, "cudaRuntimeGetVersion", &runtime_version)) {
        out << " | cuda " << (runtime_version / 1000) << '.' << ((runtime_version % 1000) / 10);
    } else {
        out << " | cuda n/a";
    }

    int driver_version = 0;
    if (query_cuda_version(kCudartLibraryNames, "cudaDriverGetVersion", &driver_version)) {
        out << " | driver cuda " << (driver_version / 1000) << '.'
            << ((driver_version % 1000) / 10);
    } else {
        out << " | driver n/a";
    }

    return out.str();
}

std::string memory_line() {
    return "host " + host_ram_line() + "; vram " + device_vram_line();
}

std::string kv_cache_storage_name(ninfer::KvCacheStorage storage) {
    switch (storage) {
        case ninfer::KvCacheStorage::BFloat16:
            return "bf16";
        case ninfer::KvCacheStorage::Int8Group64:
            return "int8-g64";
    }
    return "unknown";
}

std::string speculative_backend_name(ninfer::SpeculativeBackend backend) {
    switch (backend) {
        case ninfer::SpeculativeBackend::None:
            return "none";
        case ninfer::SpeculativeBackend::Mtp:
            return "mtp";
        case ninfer::SpeculativeBackend::DFlash:
            return "dflash";
    }
    return "unknown";
}

} // namespace ninfer::serve::probe