#pragma once
namespace clarabel::detail {
// Shared by float conversion and JSON so every setting survives a round trip.
template <class Fn, class... Settings>
void visit_settings(Fn visit, Settings &...s) {
#define CLARABEL_SETTING(name) visit(#name, s.name...);
#include "settings_fields.inc"
#undef CLARABEL_SETTING
}
} // namespace clarabel::detail
