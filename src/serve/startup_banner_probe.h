#pragma once

#include "ninfer/memory_plan.h"   // ninfer::KvCacheStorage, ninfer::SpeculativeBackend

#include <cstddef>
#include <string>
#include <string_view>

namespace ninfer::serve::probe {

std::string format_bytes(std::size_t bytes);
std::string_view env_view(const char* name);

std::string environment_line();   // "Ubuntu 24.04 | cuda 12.4 | driver cuda 12.4"
std::string memory_line();        // "host 64.00 GiB; vram dev0 .../..."

std::string kv_cache_storage_name(ninfer::KvCacheStorage storage);
std::string speculative_backend_name(ninfer::SpeculativeBackend backend);

} // namespace ninfer::serve::probe