#include "ninfer/memory_plan.h"
#include <nlohmann/json.hpp>
#include "product/load_progress/load_progress.h"
#include "serve/console_log.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/serve_options.h"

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

#ifdef NINFER_WITH_PROMETHEUS
#include "opentelemetry/exporters/prometheus/exporter_factory.h"
#include "opentelemetry/exporters/prometheus/exporter_options.h"
#include "opentelemetry/metrics/provider.h"
#include "opentelemetry/metrics/sync_instruments.h"
#include "opentelemetry/sdk/metrics/meter_provider.h"
#include "opentelemetry/sdk/metrics/meter_provider_factory.h"
#include "opentelemetry/sdk/metrics/provider.h"
#include "opentelemetry/sdk/resource/resource.h"
#include "opentelemetry/sdk/metrics/view/view_registry.h"

#include <cstdlib>
#include <memory>
#endif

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

#ifdef NINFER_WITH_PROMETHEUS
namespace metrics_api      = opentelemetry::metrics;
namespace metrics_sdk      = opentelemetry::sdk::metrics;
namespace metrics_exporter = opentelemetry::exporter::metrics;

// Endpoint метрик: по умолчанию localhost:9464 (читает OTEL_EXPORTER_PROMETHEUS_HOST/PORT),
// можно переопределить одной переменной NINFER_METRICS_ADDR=host:port.
void init_metrics() {
    try {
        metrics_exporter::PrometheusExporterOptions opts;
        if (const char* addr = std::getenv("NINFER_METRICS_ADDR"); addr != nullptr && *addr != '\0') {
            opts.url = addr;
        }
        auto reader   = metrics_exporter::PrometheusExporterFactory::Create(opts);
        auto resource = opentelemetry::sdk::resource::Resource::Create(
            {{"service.name", "ninfer-serve"}});   // мерджится с дефолтами SDK, ваш атрибут переопределяет
        // auto provider = metrics_sdk::MeterProviderFactory::Create();
        auto provider = metrics_sdk::MeterProviderFactory::Create(
            std::make_unique<metrics_sdk::ViewRegistry>(), resource);        
        static_cast<metrics_sdk::MeterProvider*>(provider.get())->AddMetricReader(std::move(reader));
        std::shared_ptr<metrics_api::MeterProvider> shared(std::move(provider));
        metrics_sdk::Provider::SetMeterProvider(shared);
        ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Info,
                                         "metrics on http://" + opts.url + "/metrics");
    } catch (const std::exception& exception) {
        // Занятый порт метрик не должен ронять инференс-сервер.
        ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Error,
                                         std::string("metrics disabled: ") + exception.what());
    }
}

// Сбрасывает глобальный провайдер и останавливает HTTP-поток экспортёра при выходе из main.
struct MetricsGuard {
    ~MetricsGuard() {
        const std::shared_ptr<metrics_api::MeterProvider> none;
        metrics_sdk::Provider::SetMeterProvider(none);
    }
};

// Инструменты должны жить всё время работы сервера — держим их одним объектом в main().
struct ServeMetrics {
    opentelemetry::nostd::unique_ptr<metrics_api::Gauge<double>>  load_seconds;
    opentelemetry::nostd::unique_ptr<metrics_api::Gauge<double>>  warmup_seconds;
    opentelemetry::nostd::unique_ptr<metrics_api::Gauge<int64_t>> kv_capacity_tokens;
    opentelemetry::nostd::unique_ptr<metrics_api::Gauge<int64_t>> runtime_reservation_bytes;
    opentelemetry::nostd::unique_ptr<metrics_api::Gauge<int64_t>> free_after_startup_bytes;
    opentelemetry::nostd::unique_ptr<metrics_api::Gauge<int64_t>> kv_headroom_bytes;
};

ServeMetrics make_serve_metrics() {
    auto meter = metrics_api::Provider::GetMeterProvider()->GetMeter("ninfer-serve", "1.0.0");
    ServeMetrics m;
    m.load_seconds   = meter->CreateDoubleGauge("ninfer.model.load.duration", "Model load time", "s");
    m.warmup_seconds = meter->CreateDoubleGauge("ninfer.warmup.duration", "Warmup time", "s");
    m.kv_capacity_tokens = meter->CreateInt64Gauge("ninfer.kv.capacity.tokens", "Resolved KV capacity", "");
    m.runtime_reservation_bytes = meter->CreateInt64Gauge("ninfer.memory.runtime.reservation", "Runtime reservation", "By");
    m.free_after_startup_bytes  = meter->CreateInt64Gauge("ninfer.memory.free.after.startup", "Free VRAM after startup", "By");
    m.kv_headroom_bytes = meter->CreateInt64Gauge("ninfer.kv.capacity.headroom", "KV capacity headroom", "By");
    return m;
}
#endif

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
#ifdef NINFER_WITH_PROMETHEUS
        init_metrics();
        MetricsGuard metrics_guard;
#endif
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
        // std::ostringstream loaded;
        // loaded << "model loaded in "
        //        << std::chrono::duration<double>(Clock::now() - load_start).count() << " s";
        const double load_seconds =
            std::chrono::duration<double>(Clock::now() - load_start).count();
        std::ostringstream loaded;
        loaded << "model loaded in " << load_seconds << " s";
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
        // service.warmup();
        [[maybe_unused]] const auto warmup_start = Clock::now();
        service.warmup();
#ifdef NINFER_WITH_PROMETHEUS
        ServeMetrics metrics = make_serve_metrics();
        metrics.load_seconds->Record(load_seconds);
        metrics.warmup_seconds->Record(
            std::chrono::duration<double>(Clock::now() - warmup_start).count());
        metrics.kv_capacity_tokens->Record(static_cast<int64_t>(memory.kv_capacity));
        metrics.runtime_reservation_bytes->Record(static_cast<int64_t>(memory.runtime_reservation_bytes));
        metrics.free_after_startup_bytes->Record(static_cast<int64_t>(memory.available_after_startup_bytes));
        metrics.kv_headroom_bytes->Record(static_cast<int64_t>(memory.kv_capacity_headroom_bytes));
#endif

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
