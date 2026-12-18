#include "grassland/rhi/backend/backend_shader_cache.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#ifdef __APPLE__
#include <TargetConditionals.h>
#endif

#include "grassland/rhi/backend/backend_util.h"
#include "grassland/util/log.h"
#include "grassland/util/sha256.h"

namespace grassland::rhi::backend {
namespace {
ShaderTargetPlatform HostPlatform() {
#if defined(__OHOS__)
  return ShaderTargetPlatform::OHOS;
#elif defined(_WIN32)
  return ShaderTargetPlatform::Windows;
#elif defined(__APPLE__) && TARGET_OS_IPHONE
  return ShaderTargetPlatform::IOS;
#elif defined(__APPLE__)
  return ShaderTargetPlatform::MacOS;
#elif defined(__linux__)
  return ShaderTargetPlatform::Linux;
#endif
  return ShaderTargetPlatform::Native;
}

thread_local ShaderCacheSettings settings = [] {
  ShaderCacheSettings value;
  value.target_platform = HostPlatform();
  value.ios = value.target_platform == ShaderTargetPlatform::IOS;
  return value;
}();

bool ValidKey(const std::string &key) {
  return !key.empty() && std::all_of(key.begin(), key.end(), [](unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-';
  });
}

// A directory reservation gives each writer exclusive ownership of its temporary
// file, including across processes. Readers only ever see complete payloads.
bool WriteRuntimeCache(const std::string &key, const std::vector<uint8_t> &data) {
  std::error_code ec;
  std::filesystem::path reservation;
  for (int attempt = 0; attempt < 16; ++attempt) {
    auto candidate = settings.directory /
                     (key + ".tmp-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (std::filesystem::create_directory(candidate, ec)) {
      reservation = std::move(candidate);
      break;
    }
    if (ec)
      break;
  }
  if (reservation.empty()) {
    LogWarning("Runtime shader cache is not writable: " + settings.directory.string());
    return true;
  }
  const auto temp = reservation / "payload";
  std::ofstream file(temp, std::ios::binary | std::ios::trunc);
  file << ShaderCacheKey({std::string(data.begin(), data.end())});
  file.write(reinterpret_cast<const char *>(data.data()), data.size());
  file.close();
  if (file) {
    const auto path = settings.directory / key;
    std::filesystem::rename(temp, path, ec);
    if (ec) {
      // Windows does not replace an existing destination. Keep a valid winner
      // from another writer; replace only a missing or corrupt cache entry.
      std::vector<uint8_t> existing;
      if (!ReadShaderCache(key, existing)) {
        std::filesystem::remove(path, ec);
        std::filesystem::rename(temp, path, ec);
      } else {
        ec.clear();
      }
    }
    if (ec)
      LogWarning("Cannot finalize runtime shader cache " + key + ": " + ec.message());
  } else {
    LogWarning("Cannot write runtime shader cache " + key);
  }
  std::filesystem::remove(temp, ec);
  std::filesystem::remove(reservation, ec);
  return true;
}
}  // namespace

bool ConfigureShaderCache(const ShaderCacheSettings &value) {
  if (value.runtime_cache && value.read_only) {
    ReportError(-1, "Runtime shader caching requires writable mode");
    return false;
  }
  if (!value.directory.empty()) {
    std::error_code error;
    if (!value.read_only)
      std::filesystem::create_directories(value.directory, error);
    if (error || !std::filesystem::is_directory(value.directory, error)) {
      ReportError(-1, "Shader cache directory is unavailable: " + value.directory.string());
      return false;
    }
  }
  auto normalized = value;
  if (value.ios && value.target_platform != ShaderTargetPlatform::Native &&
      value.target_platform != ShaderTargetPlatform::IOS) {
    ReportError(-1, "Conflicting shader target and iOS policy");
    return false;
  }
  if (normalized.target_platform == ShaderTargetPlatform::Native) {
    if (normalized.ios)
      normalized.target_platform = ShaderTargetPlatform::IOS;
    else {
      normalized.target_platform = HostPlatform();
    }
  }
  normalized.ios = normalized.target_platform == ShaderTargetPlatform::IOS;
  settings = normalized;
  return true;
}

const ShaderCacheSettings &GetShaderCacheSettings() {
  return settings;
}

std::string ShaderCacheKey(const std::vector<std::string> &parts) {
  SHA256 hash;
  for (auto &p : parts) {
    hash.Update(std::to_string(p.size()) + ":");
    hash.Update(p);
  }
  return hash.Finish();
}

bool ReadShaderCache(const std::string &key, std::vector<uint8_t> &data) {
  data.clear();
  if (settings.directory.empty() || !ValidKey(key))
    return false;
  std::ifstream file(settings.directory / key, std::ios::binary | std::ios::ate);
  if (!file) {
    if (settings.read_only)
      ReportError(-1, "Missing bundled shader " + key);
    return false;
  }
  auto n = file.tellg();
  if (n < 64 || n > 128 * 1024 * 1024) {
    if (!settings.runtime_cache)
      ReportError(-1, "Invalid shader cache size: " + key);
    return false;
  }
  file.seekg(0);
  std::string digest(64, '\0');
  file.read(digest.data(), 64);
  std::vector<uint8_t> bytes(static_cast<size_t>(n) - 64);
  file.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
  if (!file || ShaderCacheKey({std::string(bytes.begin(), bytes.end())}) != digest) {
    if (!settings.runtime_cache)
      ReportError(-1, "Corrupt shader cache: " + key);
    return false;
  }
  data = std::move(bytes);
  return true;
}

bool WriteShaderCache(const std::string &key, const std::vector<uint8_t> &data) {
  if (!ValidKey(key))
    return false;
  if (settings.directory.empty() || settings.read_only)
    return true;
  if (settings.runtime_cache)
    return WriteRuntimeCache(key, data);
  auto path = settings.directory / key;
  auto temp = path.string() + ".tmp";
  std::ofstream file(temp, std::ios::binary | std::ios::trunc);
  file << ShaderCacheKey({std::string(data.begin(), data.end())});
  file.write(reinterpret_cast<const char *>(data.data()), data.size());
  file.close();
  if (!file) {
    ReportError(-1, "Cannot write shader cache " + key);
    return false;
  }
  std::error_code ec;
  std::filesystem::rename(temp, path, ec);
  if (ec)
    ReportError(-1, "Cannot finalize shader cache " + key + ": " + ec.message());
  return !ec;
}

bool ReadShaderThreadGroup(const std::string &key, std::array<uint32_t, 3> &size) {
  std::vector<uint8_t> bytes;
  if (!ReadShaderCache("threads-" + key, bytes) || bytes.size() != 12)
    return false;
  for (size_t i = 0; i < 3; ++i) {
    size[i] = 0;
    for (size_t j = 0; j < 4; ++j)
      size[i] |= uint32_t(bytes[i * 4 + j]) << (j * 8);
    if (!size[i])
      return false;
  }
  return true;
}

bool WriteShaderThreadGroup(const std::string &key, const std::array<uint32_t, 3> &size) {
  std::vector<uint8_t> bytes(12);
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 4; ++j)
      bytes[i * 4 + j] = uint8_t(size[i] >> (j * 8));
  return WriteShaderCache("threads-" + key, bytes);
}
}  // namespace grassland::rhi::backend
