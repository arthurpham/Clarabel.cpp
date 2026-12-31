#pragma once
#include "scaling.hpp"
namespace clarabel::detail {
bool threeRowRay(const M &A, const V &b, const std::vector<bool> &inequality,
                 const DefaultSettings<> &o, const V *slack, V &z);
bool boundRay(const M &A, const V &b, const std::vector<bool> &inequality,
              double tol, V &z, double resolution = 0.);
bool validQpRay(const M &P, const V &q, const M &A, const V &b, bool primal,
                const V &ray, const V &slack, double tol,
                const std::vector<bool> *inequality = nullptr);
bool polishQpRay(const M &P, const V &q, const M &A, const V &b,
                 const std::vector<bool> &inequality, const Scaling &sc,
                 const DefaultSettings<> &o, bool primal, V &x, V &s, V &z,
                 const std::vector<SupportedConeT<>> *cones = nullptr);
} // namespace clarabel::detail
