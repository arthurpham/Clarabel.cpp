// JSON schema compatible with Clarabel.rs' default solver.
#include "clarabel.hpp"
#include "settings_fields.hpp"
#include <nlohmann/json.hpp>

namespace clarabel {
namespace {
using Json = nlohmann::json;
using Matrix = Eigen::SparseMatrix<double>;
using Vector = Eigen::VectorXd;
using Settings = DefaultSettings<>;

template <class T> T scalar(const Json &v) {
  if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
    if (!v.is_number_unsigned() ||
        v.get<uint64_t>() > std::numeric_limits<T>::max())
      throw std::invalid_argument("expected nonnegative integer in range");
  } else if constexpr (std::is_floating_point_v<T>) {
    if (!v.is_number())
      throw std::invalid_argument("expected numeric value");
  }
  return v.get<T>();
}

void check_array(const Json &v) {
  if (!v.is_array() || v.size() > std::numeric_limits<int>::max())
    throw std::invalid_argument("invalid or oversized array");
}

Vector vector_from_json(const Json &v) {
  check_array(v);
  Vector out(v.size());
  for (int i = 0; i < out.size(); ++i)
    out[i] = scalar<double>(v[i]);
  return out;
}

Json matrix_json(const Matrix &a) {
  // Eigen guarantees contiguous CSC arrays for compressed inputs.
  Json j{{"m", a.rows()}, {"n", a.cols()}};
  j["colptr"] =
      std::vector<int>(a.outerIndexPtr(), a.outerIndexPtr() + a.cols() + 1);
  if (a.nonZeros()) {
    j["rowval"] =
        std::vector<int>(a.innerIndexPtr(), a.innerIndexPtr() + a.nonZeros());
    j["nzval"] = std::vector<double>(a.valuePtr(), a.valuePtr() + a.nonZeros());
  } else {
    j["rowval"] = j["nzval"] = Json::array();
  }
  return j;
}

Matrix matrix_from_json(const Json &j) {
  int m = scalar<int>(j.at("m")), n = scalar<int>(j.at("n"));
  const auto &cols = j.at("colptr"), &rows = j.at("rowval"),
             &values = j.at("nzval");
  check_array(cols);
  check_array(rows);
  check_array(values);
  if (cols.size() != size_t(n) + 1 || scalar<int>(cols[0]) != 0 ||
      rows.size() != values.size() ||
      size_t(scalar<int>(cols.back())) != rows.size())
    throw std::invalid_argument("inconsistent CSC arrays");

  Matrix a(m, n);
  a.reserve(rows.size());
  int k = 0;
  for (int col = 0; col < n; ++col) {
    int end = scalar<int>(cols[col + 1]), previous = -1;
    if (end < k || size_t(end) > rows.size())
      throw std::invalid_argument("invalid CSC column pointer");
    a.startVec(col);
    for (; k < end; ++k) {
      int row = scalar<int>(rows[k]);
      if (row <= previous || row >= m)
        throw std::invalid_argument("invalid or unsorted CSC row index");
      a.insertBack(row, col) = scalar<double>(values[k]);
      previous = row;
    }
  }
  a.finalize();
  return a;
}

Json cone_json(const SupportedConeT<> &c) {
  switch (c.kind) {
  case ConeKind::Zero:
    return {{"ZeroConeT", c.dim}};
  case ConeKind::Nonnegative:
    return {{"NonnegativeConeT", c.dim}};
  case ConeKind::SecondOrder:
    return {{"SecondOrderConeT", c.dim}};
  case ConeKind::Exponential:
    return {{"ExponentialConeT", Json::array()}};
  case ConeKind::Power:
    return {{"PowerConeT", c.alpha.front()}};
  case ConeKind::GenPower:
    return {{"GenPowerConeT", {c.alpha, c.dim - c.alpha.size()}}};
  case ConeKind::PSDTriangle:
    return {{"PSDTriangleConeT", c.order}};
  }
  throw std::invalid_argument("unknown cone");
}

SupportedConeT<> cone_from_json(const Json &j) {
  if (!j.is_object() || j.size() != 1)
    throw std::invalid_argument("expected one cone variant");
  const auto &key = j.begin().key();
  const auto &v = *j.begin();
  if (key == "ZeroConeT")
    return ZeroConeT<>(scalar<int>(v));
  if (key == "NonnegativeConeT")
    return NonnegativeConeT<>(scalar<int>(v));
  if (key == "SecondOrderConeT")
    return SecondOrderConeT<>(scalar<int>(v));
  if (key == "ExponentialConeT" && v.is_array() && v.empty())
    return ExponentialConeT<>();
  if (key == "PowerConeT")
    return PowerConeT<>(scalar<double>(v));
  if (key == "GenPowerConeT" && v.is_array() && v.size() == 2)
    return GenPowerConeT<>(vector_from_json(v[0]), scalar<int>(v[1]));
  if (key == "PSDTriangleConeT")
    return PSDTriangleConeT<>(scalar<int>(v));
  throw std::invalid_argument("unknown or invalid cone: " + key);
}

Json settings_json(Settings s) {
  // Rust uses the largest finite f64 as the sentinel for unlimited time.
  if (std::isinf(s.time_limit))
    s.time_limit = std::numeric_limits<double>::max();
  Json j;
  detail::visit_settings(
      [&](const char *key, const auto &value) { j[key] = value; }, s);
  return j;
}

Settings settings_from_json(const Json &j) {
  if (!j.is_object())
    throw std::invalid_argument("expected a settings object");
  Settings s;
  detail::visit_settings(
      [&](const char *key, auto &value) {
        if (j.contains(key))
          value = scalar<std::decay_t<decltype(value)>>(j.at(key));
      },
      s);
  if (s.time_limit == std::numeric_limits<double>::max())
    s.time_limit = std::numeric_limits<double>::infinity();
  return s;
}
} // namespace

template <>
void DefaultSolver<double>::save_to_file(const std::string &path) const {
  Json cones = Json::array();
  for (const auto &c : cone_specs)
    cones.push_back(cone_json(c));
  Json problem{{"P", matrix_json(P.triangularView<Eigen::Upper>())},
               {"A", matrix_json(A)},
               {"q", std::vector<double>(q.begin(), q.end())},
               {"b", std::vector<double>(b.begin(), b.end())},
               {"cones", std::move(cones)},
               {"settings", settings_json(settings)}};
  std::ofstream out;
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out.open(path);
  out << problem;
  out.close();
}

template <>
DefaultSolver<double> DefaultSolver<double>::load_from_file(
    const std::string &path,
    std::optional<DefaultSettings<>> override_settings) {
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("cannot open Clarabel problem: " + path);
  try {
    const Json problem = Json::parse(in);
    const auto &encoded = problem.at("cones");
    check_array(encoded);
    std::vector<SupportedConeT<>> cones;
    for (const auto &c : encoded)
      cones.push_back(cone_from_json(c));
    Settings opt;
    if (problem.contains("settings"))
      opt = settings_from_json(problem.at("settings"));
    return DefaultSolver(
        matrix_from_json(problem.at("P")), vector_from_json(problem.at("q")),
        matrix_from_json(problem.at("A")), vector_from_json(problem.at("b")),
        cones, override_settings.value_or(opt));
  } catch (const Json::exception &e) {
    throw std::invalid_argument(std::string("invalid Clarabel JSON: ") +
                                e.what());
  }
}
} // namespace clarabel
