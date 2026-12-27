#pragma once
#include "scaling.hpp"
namespace clarabel::detail {
bool validQpRay(const M &P, const V &q, const M &A, const V &b, bool primal,
                const V &ray, const V &slack, double tol);
bool validScaledRay(const M &P, const V &q, const M &A, const V &b, bool primal,
                    const V &ray, const V &slack, double scale, double tol);
bool polishQpRay(const M &P, const V &q, const M &A, const V &b,
                 const std::vector<bool> &inequality, const Scaling &sc,
                 const DefaultSettings<> &o, bool primal, V &x, V &s, V &z);
} // namespace clarabel::detail
