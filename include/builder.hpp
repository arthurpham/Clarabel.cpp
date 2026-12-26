#pragma once
#include "clarabel.hpp"
#include <utility>

namespace clarabel {
// Keep the fluent API in sync with DefaultSettings by deriving every
// parameter type from its corresponding settings field.
template <class T = double> class DefaultSettingsBuilder {
  DefaultSettings<T> settings = DefaultSettings<T>::default_settings();

public:
  static DefaultSettingsBuilder default_settings() { return {}; }
  DefaultSettings<T> build() const { return settings; }

#define CLARABEL_SETTING(field)                                                \
  DefaultSettingsBuilder &field(decltype(settings.field) value) {              \
    settings.field = std::move(value);                                         \
    return *this;                                                              \
  }
#include "settings_fields.inc"
#undef CLARABEL_SETTING
};
} // namespace clarabel
