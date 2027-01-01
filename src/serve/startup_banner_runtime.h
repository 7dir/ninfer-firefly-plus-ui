#pragma once

#include "ninfer/memory_plan.h"      // ninfer::MemorySummary
#include "serve/serve_options.h"     // ServeOptions

#include <string_view>

namespace ninfer::serve {

// Собирает BannerData из options + memory summary и печатает в stdout.
// Цвет включается только для интерактивного терминала (isatty + NO_COLOR/TERM).
void print_startup_banner(const ServeOptions& options,
                          const ninfer::MemorySummary& memory,
                          std::string_view public_model_id);

} // namespace ninfer::serve