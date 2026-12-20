#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace eonopt {
using Vector = std::vector<double>;
using Matrix = std::vector<Vector>;
using Model = std::function<Vector(const Vector&)>; // physical coordinates
using ScalarModel = std::function<double(const Vector&)>;

enum class Scale { linear, logarithmic };
struct Parameter { std::string name; double lower, upper; Scale scale = Scale::linear; };
class ParameterSpace {
public:
    explicit ParameterSpace(std::vector<Parameter> parameters);
    std::size_t size() const noexcept { return parameters_.size(); }
    const std::vector<Parameter>& parameters() const noexcept { return parameters_; }
    Vector normalize(const Vector& physical) const;
    Vector denormalize(const Vector& unit) const;
    Vector physical_per_unit(const Vector& unit) const;
private:
    std::vector<Parameter> parameters_;
};

class BudgetExhausted : public std::runtime_error {
public: BudgetExhausted() : std::runtime_error("model evaluation budget exhausted") {} };
namespace detail { class JacobianPlan; }
class Evaluator {
public:
    Evaluator(ParameterSpace space, Model model,
              std::size_t limit = std::numeric_limits<std::size_t>::max());
    Evaluator(const Evaluator&) = delete;
    Evaluator& operator=(const Evaluator&) = delete;
    const ParameterSpace& space() const noexcept { return space_; }
    std::size_t calls() const noexcept { return calls_; }
    std::size_t remaining() const noexcept { return limit_ - calls_; }
    Vector evaluate(const Vector& unit);
    double scalar(const Vector& unit);
private:
    friend class detail::JacobianPlan;
    Vector evaluate_physical(const Vector& validated);
    ParameterSpace space_;
    Model model_;
    std::size_t limit_, calls_ = 0, outputs_ = 0;
};
Model scalar_model(ScalarModel model);
Model weighted_residual(Model prediction, Vector observations, Vector sigma);
double least_squares_cost(const Vector& residuals);

// All designs use independent uniform coordinates in [0,1]; logarithmic
// parameters consequently have log-uniform physical distributions.
Matrix latin_hypercube(const ParameterSpace&, std::size_t n, std::uint64_t seed);
class SobolDesign {
public:
    SobolDesign(const ParameterSpace&, std::size_t n, std::uint64_t seed);
    std::size_t dimension() const noexcept { return a_.front().size(); }
    std::size_t base_size() const noexcept { return a_.size(); }
    std::size_t size() const noexcept { return size_; }
    Vector point(std::size_t row) const; // A, B, A_B^0, ... A_B^(d-1)
private:
    Matrix a_, b_;
    std::size_t size_;
};
struct SobolResult { Vector first, total; double variance; std::size_t evaluations; };
Vector evaluate_sobol(Evaluator&, const SobolDesign&);
SobolResult sobol_jansen(const SobolDesign&, const Vector& outputs);
struct MorrisResult { Vector mean, mean_absolute, standard_deviation; std::size_t evaluations; };
MorrisResult morris(Evaluator&, std::size_t trajectories, unsigned levels, std::uint64_t seed);

// Output rows, parameter columns; unit-coordinate derivatives by default.
// Validate every stencil and the full call budget before evaluating the model.
// A step that collapses in unit or physical coordinates throws invalid_argument.
Matrix jacobian(Evaluator&, const Vector& unit, double step = 1e-5, bool physical = false);
// Reuse an already evaluated baseline (e.g. a least-squares backend).
Matrix jacobian_from_baseline(Evaluator&, const Vector& unit, const Vector& baseline,
                              double step = 1e-5, bool physical = false);

enum class StopReason { converged, evaluation_limit, iteration_limit, roundoff_limited, failed };
const char* to_string(StopReason) noexcept;
struct OptimizeOptions { std::size_t max_evaluations = 10000; double initial_step = 0.25; double step_tolerance = 1e-7; };
struct OptimizeResult { Vector parameters; double objective; std::size_t evaluations; StopReason stop; std::string detail; };
OptimizeResult pattern_search(const ParameterSpace&, const ScalarModel&, const Vector& initial,
                              const OptimizeOptions& = {});
} // namespace eonopt
