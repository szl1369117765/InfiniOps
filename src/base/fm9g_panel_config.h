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

} // namespace infini::ops
