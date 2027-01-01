#pragma once

#include "ninfer/types.h"
#include "serve/generation_service.h"

#ifdef NINFER_WITH_PROMETHEUS

#include "opentelemetry/metrics/provider.h"
#include "opentelemetry/metrics/sync_instruments.h"

namespace ninfer::serve::otel {

namespace om = opentelemetry::metrics;

inline const char* finish_reason_name(ninfer::FinishReason r) {
    switch (r) {
        case ninfer::FinishReason::StopToken:       return "stop_token";
        case ninfer::FinishReason::StopString:      return "stop_string";
        case ninfer::FinishReason::OutputLimit:     return "length";
        case ninfer::FinishReason::ContextCapacity: return "context_capacity";
        case ninfer::FinishReason::Cancelled:       return "cancelled";
        case ninfer::FinishReason::None:            return "none";
    }
    return "unknown";
}

struct Instruments {
    opentelemetry::nostd::unique_ptr<om::Counter<uint64_t>> prompt_tokens, cached_tokens,
        generated_tokens, mtp_proposed, mtp_accepted, requests_done, requests_failed;
    opentelemetry::nostd::unique_ptr<om::Histogram<double>> ttft, duration;
    opentelemetry::nostd::unique_ptr<om::Gauge<int64_t>> running, waiting, prefilling, decode_ready;
};

// Создаётся лениво при первом запросе — глобальный провайдер к тому моменту уже установлен в main().
inline Instruments& instruments() {
    static Instruments inst = [] {
        auto meter = om::Provider::GetMeterProvider()->GetMeter("ninfer-serve", "1.0.0");
        Instruments i;
        // unit "" намеренно: "tokens" уже в имени, иначе экспортёр добавит лишний суффикс
        i.prompt_tokens    = meter->CreateUInt64Counter("ninfer.tokens.prompt", "Prompt tokens (incl. cache hits)", "");
        i.cached_tokens    = meter->CreateUInt64Counter("ninfer.tokens.cached", "Prefix-cache hit tokens", "");
        i.generated_tokens = meter->CreateUInt64Counter("ninfer.tokens.generated", "Generated tokens", "");
        i.mtp_proposed     = meter->CreateUInt64Counter("ninfer.mtp.draft.proposed", "MTP draft tokens proposed", "");
        i.mtp_accepted     = meter->CreateUInt64Counter("ninfer.mtp.draft.accepted", "MTP draft tokens accepted", "");
        i.requests_done    = meter->CreateUInt64Counter("ninfer.requests.success", "Finished requests", "");
        i.requests_failed  = meter->CreateUInt64Counter("ninfer.requests.failed", "Failed requests", "");
        i.ttft             = meter->CreateDoubleHistogram("ninfer.request.ttft", "Time to first token", "s");
        i.duration         = meter->CreateDoubleHistogram("ninfer.request.duration", "End-to-end request time", "s");
        i.running          = meter->CreateInt64Gauge("ninfer.requests.running", "Running requests", "");
        i.waiting          = meter->CreateInt64Gauge("ninfer.requests.waiting", "Queued requests", "");
        i.prefilling       = meter->CreateInt64Gauge("ninfer.requests.prefilling", "Prefilling requests", "");
        i.decode_ready     = meter->CreateInt64Gauge("ninfer.requests.decode_ready", "Decode-ready requests", "");
        return i;
    }();
    return inst;
}

inline void record_request_done(const GenerationOutcome& o) {
    auto& i = instruments();
    i.prompt_tokens->Add(static_cast<std::uint64_t>(o.prompt_tokens));
    i.cached_tokens->Add(o.metrics.prefix_cache_hit_tokens);
    i.generated_tokens->Add(static_cast<std::uint64_t>(o.completion_tokens));
    i.mtp_proposed->Add(o.metrics.speculative_draft_tokens);
    i.mtp_accepted->Add(o.metrics.speculative_accepted_tokens);
    i.ttft->Record(o.metrics.ttft_seconds);
    i.duration->Record(o.metrics.total_seconds);
    i.requests_done->Add(1, {{"finish_reason", finish_reason_name(o.finish_reason)}});
}

inline void record_request_failed() { instruments().requests_failed->Add(1); }

inline void record_runtime(const ninfer::RuntimeStats& s) {
    auto& i = instruments();
    i.running->Record(s.running_requests);
    i.waiting->Record(s.waiting_requests);
    i.prefilling->Record(s.prefilling_requests);
    i.decode_ready->Record(s.decode_ready_requests);
}

} // namespace ninfer::serve::otel

#else

namespace ninfer::serve::otel {
inline void record_request_done(const GenerationOutcome&) {}
inline void record_request_failed() {}
inline void record_runtime(const ninfer::RuntimeStats&) {}
} // namespace ninfer::serve::otel

#endif
