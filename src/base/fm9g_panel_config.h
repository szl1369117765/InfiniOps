#pragma once
#include "operator.h"
namespace infini::ops {
// Explicit private FM9G TP8 decode layout [N/16,K/16,16,16]. A plain
// channel-major matrix must never be inferred to have this layout by shape.
class FM9GPanelConfig final : public Config {
 public:
  std::unique_ptr<Config> Clone() const override {
    return std::make_unique<FM9GPanelConfig>(*this);
  }
};

// Quantizer and GEMM must agree on the private [K/16,16,16] input layout.
// Use a separate config type so a normal 16-row matrix is never reinterpreted.
class FM9GInterleavedConfig final : public Config {
 public:
  std::unique_ptr<Config> Clone() const override {
    return std::make_unique<FM9GInterleavedConfig>(*this);
  }
};
// The 1024-wide attention output retains row-major activations. Request its
// streaming GEMM explicitly, independently of the interleaved layout.
class FM9GLongOutputConfig final : public Config {
 public:
  std::unique_ptr<Config> Clone() const override {
    return std::make_unique<FM9GLongOutputConfig>(*this);
  }
};
} // namespace infini::ops
