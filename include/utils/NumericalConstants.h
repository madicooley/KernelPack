#pragma once

// pi, the same double value as the non-standard M_PI macro.
inline constexpr double kPi = 3.14159265358979323846;

// Fixed stabilizer used when a polynomial-basis row has a near-zero squared norm.
inline constexpr float kPolyPreconditionerEpsilon = 1e-12f;
