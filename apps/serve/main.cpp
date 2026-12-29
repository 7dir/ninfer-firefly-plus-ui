#include "ninfer/memory_plan.h"
#include <nlohmann/json.hpp>
#include "product/load_progress/load_progress.h"
#include "serve/console_log.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/serve_options.h"
#include "serve/startup_banner.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdlib>
#include <dlfcn.h>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string_view>
#include <unistd.h>
#include <utility>

namespace {

std::atomic<ninfer::serve::HttpServer*> g_server{nullptr};

void handle_signal(int) {
    ninfer::serve::HttpServer* server = g_server.load();
    if (server != nullptr) { server->stop(); }
}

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

// --- Startup banner data collection ------------------------------------
// The banner renderer (serve/startup_banner.h) is CUDA-free. This file
// collects the environment facts through dlopen so the translation unit
// compiles without CUDA headers; every query degrades to "n/a" when the
// library or device is unavailable.

std::string_view env_view(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr ? std::string_view(value) : std::string_view();
}

std::string read_text_file(const char* path) {
    std::ifstream in(path);
    if (!in) { return {}; }
    std::ostringstream contents;
    contents << in.rdbuf();
    return contents.str();
}

std::string os_pretty_name() {
    const std::string os_release = read_text_file("/etc/os-release");
    constexpr std::string_view key = "PRETTY_NAME=";
    const std::size_t found = os_release.find(key);
    if (found == std::string::npos) { return "Linux"; }
    std::size_t begin = found + key.size();
    if (begin < os_release.size() && (os_release[begin] == '"' || os_release[begin] == '\'')) {
        const char quote = os_release[begin];
        ++begin;
        const std::size_t end = os_release.find(quote, begin);
        if (end != std::string::npos) { return os_release.substr(begin, end - begin); }
    }
    const std::size_t end = os_release.find('\n', begin);
    return os_release.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
}

std::string host_ram_line() {
    const std::string meminfo = read_text_file("/proc/meminfo");
    constexpr std::string_view key = "MemTotal:";
    const std::size_t found = meminfo.find(key);
    if (found == std::string::npos) { return "n/a"; }
    std::istringstream line(meminfo.substr(found));
    std::string label;
    double kib = 0.0;
    if (!(line >> label >> kib)) { return "n/a"; }
    return format_bytes(static_cast<std::size_t>(kib * 1024.0));
}

void* open_first_library(const char* const* names) {
    for (const char* const* name = names; *name != nullptr; ++name) {
        void* handle = dlopen(*name, RTLD_LAZY | RTLD_LOCAL);
        if (handle != nullptr) { return handle; }
    }
    return nullptr;
}

constexpr const char* const kCudartLibraryNames[] = {
    "libcudart.so.12", "libcudart.so.13", "libcudart.so",
    "/usr/local/cuda/lib64/libcudart.so.12", nullptr};
constexpr const char* const kDriverLibraryNames[] = {"libcuda.so.1", "libcuda.so", nullptr};

using cuda_version_fn = int (*)(int*);

bool query_cuda_version(const char* const* library_names, const char* symbol, int* version) {
    void* handle = open_first_library(library_names);
    if (handle == nullptr) { return false; }
    const auto query = reinterpret_cast<cuda_version_fn>(dlsym(handle, symbol));
    if (query == nullptr) {
        dlclose(handle);
        return false;
    }
    const int result = query(version);
    dlclose(handle);
    return result == 0;
}

std::string environment_line() {
    std::ostringstream out;
    out << os_pretty_name();
    int runtime_version = 0;
    if (query_cuda_version(kCudartLibraryNames, "cudaRuntimeGetVersion", &runtime_version)) {
        out << " | cuda " << runtime_version / 1000 << '.' << (runtime_version % 1000) / 10;
    } else {
        out << " | cuda n/a";
    }
    int driver_version = 0;
    if (query_cuda_version(kDriverLibraryNames, "cudaDriverGetVersion", &driver_version)) {
        out << " | driver " << driver_version / 1000 << '.' << driver_version % 1000;
    } else {
        out << " | driver n/a";
    }
    return out.str();
}

std::string device_vram_line() {
    using cuda_get_device_count_fn = int (*)(int*);
    using cuda_set_device_fn = int (*)(int);
    using cuda_mem_get_info_fn = int (*)(std::size_t*, std::size_t*);

    void* handle = open_first_library(kCudartLibraryNames);
    if (handle == nullptr) { return "n/a"; }
    const cuda_get_device_count_fn get_count =
        reinterpret_cast<cuda_get_device_count_fn>(dlsym(handle, "cudaGetDeviceCount"));
    const cuda_set_device_fn set_device =
        reinterpret_cast<cuda_set_device_fn>(dlsym(handle, "cudaSetDevice"));
    const cuda_mem_get_info_fn mem_get_info =
        reinterpret_cast<cuda_mem_get_info_fn>(dlsym(handle, "cudaMemGetInfo"));
    std::string out;
    bool any = false;
    int count = 0;
    if (get_count != nullptr && set_device != nullptr && mem_get_info != nullptr &&
        get_count(&count) == 0) {
        std::ostringstream devices;
        for (int device = 0; device < count; ++device) {
            if (set_device(device) != 0) { continue; }
            std::size_t free_bytes = 0;
            std::size_t total_bytes = 0;
            if (mem_get_info(&free_bytes, &total_bytes) != 0) { continue; }
            if (any) { devices << "; "; }
            devices << "dev" << device << ' ' << format_bytes(total_bytes);
            any = true;
        }
        out = devices.str();
    }
    dlclose(handle);
    return any ? out : "n/a";
}

std::string memory_line() { return "host " + host_ram_line() + "; vram " + device_vram_line(); }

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

} // namespace

int main(int argc, char** argv) {
    try {
        const bool estimate = argc > 2 && std::string_view(argv[1]) == "--estimate-memory";
        if (estimate) { --argc; ++argv; }
        const ninfer::serve::ServeOptions options = ninfer::serve::parse_serve_options(argc, argv);
        if (options.help_requested) {
            std::cout << ninfer::serve::serve_usage_text(argv[0]);
            return 0;
        }
        if (options.help_json_requested) {
            std::cout << ninfer::serve::serve_help_json() << '\n';
            return 0;
        }

        if (estimate) {
            const auto plan = ninfer::estimate_qwen4_memory(ninfer::serve::make_engine_options(options));
            nlohmann::json rows = nlohmann::json::array();
            for (int rank = 0; rank < plan.tp; ++rank) {
                const auto& row = plan.devices[rank];
                rows.push_back({{"weights", row.weights_bytes}, {"kv", row.kv_pool_bytes},
                                {"state", row.sequence_bytes - row.kv_pool_bytes}, {"workspace", row.workspace_bytes}});
            }
            std::cout << rows.dump() << '\n';
            return 0;
        }
        using Clock = std::chrono::steady_clock;
        ninfer::serve::HttpServer server(options);
        if (!server.bind()) {
            ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Error,
                                             "failed to bind " + options.host + ':' +
                                                 std::to_string(options.port));
            return 1;
        }

        ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Info, "loading model...");
        auto load_progress_options        = ninfer::product::stderr_load_progress_options();
        load_progress_options.line_prefix = [] {
            return ninfer::serve::current_console_log_prefix(ninfer::serve::ConsoleLogLevel::Info);
        };
        ninfer::product::LoadProgressRenderer load_progress(std::cerr,
                                                            std::move(load_progress_options));
        const auto load_start = Clock::now();
        ninfer::serve::GenerationService service(options, load_progress.callback());
        server.attach(service);
        std::ostringstream loaded;
        loaded << "model loaded in "
               << std::chrono::duration<double>(Clock::now() - load_start).count() << " s";
        ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Info, loaded.str());

        const ninfer::MemorySummary memory = service.memory_summary();
        std::ostringstream capacity;
        capacity << "KV capacity "
                 << (memory.kv_capacity_mode == ninfer::KvCapacityMode::Automatic ? "auto"
                                                                                  : "explicit")
                 << " resolved=" << memory.kv_capacity
                 << " tokens pages=" << memory.kv_capacity_page_groups << '/'
                 << memory.kv_capacity_max_page_groups
                 << " runtime=" << format_bytes(memory.runtime_reservation_bytes)
                 << " free-after-weights=" << format_bytes(memory.available_after_weights_bytes)
                 << " free-after-startup=" << format_bytes(memory.available_after_startup_bytes)
                 << " headroom=" << format_bytes(memory.kv_capacity_headroom_bytes)
                 << " slack=" << format_bytes(memory.planned_slack_bytes)
                 << " graphs=" << format_bytes(memory.cuda_graph_observed_bytes) << '/'
                 << format_bytes(memory.cuda_graph_allowance_bytes);
        if (memory.cuda_graph_node_count != 0) {
            // Both figures are per device: at tp 2 one graph holds both devices' nodes and each
            // device is checked against the same per-device allowance.
            capacity << " graph-peer=" << format_bytes(memory.cuda_graph_peer_observed_bytes)
                     << " graph-nodes=" << memory.cuda_graph_node_count;
        }
        if (options.enable_vision) {
            const ninfer::MediaCacheSummary media = service.media_cache_summary();
            capacity << " media-workers=" << media.preprocess_threads
                     << " media-cache=" << format_bytes(media.capacity_bytes)
                     << " media-live=" << format_bytes(media.live_capacity_bytes);
        }
        ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Info, capacity.str());

        {
            ninfer::serve::BannerData banner;
            banner.build_version = ninfer::serve::kBuildVersion;
            banner.environment_line = environment_line();
            banner.memory_line = memory_line();
            banner.model_line = options.artifact_path + ' ' + server.public_model_id();
            std::string devices;
            for (std::size_t index = 0; index < options.devices.size(); ++index) {
                if (index != 0) { devices += ','; }
                devices += std::to_string(options.devices[index]);
            }
            std::string spec = "spec=" + speculative_backend_name(options.speculative.backend);
            if (options.speculative.backend != ninfer::SpeculativeBackend::None) {
                spec += "/drafts=" + std::to_string(options.speculative.draft_tokens);
            }
            banner.parameter_lines = {"tp=" + std::to_string(options.tp),
                                      "devices=" + devices,
                                      "max-context=" + std::to_string(memory.max_context),
                                      "kv-dtype=" + kv_cache_storage_name(memory.kv_cache),
                                      spec};
            const bool banner_color = ninfer::serve::startup_banner_colors_enabled(
                isatty(STDOUT_FILENO) != 0, env_view("NO_COLOR"), env_view("TERM"));
            std::cout << ninfer::serve::render_startup_banner(banner, banner_color);
        }

        ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Info, "warming up...");
        service.warmup();

        g_server.store(&server);
        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);

        std::ostringstream listening;
        listening << "listening on http://" << options.host << ':' << options.port
                  << " (model id: " << server.public_model_id()
                  << ", auth: " << (options.api_key.empty() ? "disabled" : "bearer") << ')';
        ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Info, listening.str());

        const bool ok = server.listen();
        g_server.store(nullptr);
        if (!ok) {
            ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Error,
                                             "failed to bind " + options.host + ':' +
                                                 std::to_string(options.port));
            return 1;
        }
        return 0;
    } catch (const std::exception& exception) {
        ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Error, exception.what());
        std::cerr << ninfer::serve::serve_usage_text(argv[0]);
        return 1;
    }
}
