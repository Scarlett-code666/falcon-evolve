#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "Falcons/api/falcons.hpp"

namespace {
using Clock = std::chrono::steady_clock;
constexpr int order_count = 6;
constexpr int candidate_count = 2 * order_count;
constexpr int metric_count = 5;
constexpr std::array<std::array<int, 3>, order_count> orders = {{
    {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
}};
constexpr std::array<int, 4> stock_candidates = {0, 5, 6, 11};

using Metrics = std::array<double, metric_count>;

template <class T>
std::vector<std::vector<T>> samples_for_stock_tuner(
    std::vector<T> &data, Falcons::Config &config, size_t &block_size) {
    // Mirror the three-dimensional sample recipe in FalconsAlgoInterp.hpp at 12ff00f.
    constexpr double sample_rate = 0.005;
    block_size = 32;
    const size_t shortest = *std::min_element(config.dims.begin(), config.dims.end());
    while (block_size >= shortest && block_size > 1) block_size /= 2;
    auto points_per_block = [&] { return (block_size + 1) * (block_size + 1) * (block_size + 1); };
    while (block_size >= 16 && double(points_per_block()) / config.num > 1.5 * sample_rate) {
        block_size /= 2;
    }
    block_size = std::max<size_t>(block_size, 8);
    if (points_per_block() > 0.05 * config.num || shortest < block_size ||
        config.absErrorBound == 0) {
        return {};
    }
    std::vector<std::vector<size_t>> starts;
    Falcons::profiling_block<T, 3>(
        data.data(), config.dims, starts, block_size, config.absErrorBound, block_size / 4);
    const bool profile = starts.size() * points_per_block() >= 0.5 * sample_rate * config.num;
    std::vector<std::vector<T>> samples;
    Falcons::sampleBlocks<T, 3>(
        data.data(), config.dims, block_size, samples, sample_rate, profile, starts, 0, false);
    if (samples.size() * points_per_block() >= 0.2 * config.num) return {};
    return samples;
}

template <class T>
std::array<Metrics, candidate_count> estimate_residuals(
    const std::vector<std::vector<T>> &samples, size_t side, double bound) {
    std::array<std::array<Metrics, 3>, 2> residuals{};
    std::array<size_t, 3> counts{};
    const std::array<size_t, 3> offsets = {side * side, side, 1};
    for (const auto &block : samples) {
        for (size_t i = 0; i < block.size(); ++i) {
            for (size_t axis = 0; axis < 3; ++axis) {
                const size_t coordinate = (i / offsets[axis]) % side;
                if (coordinate % 2 == 0 || coordinate < 3 || coordinate + 3 >= side) continue;
                const size_t offset = offsets[axis];
                const double mid = block[i];
                const double near = double(block[i - offset]) + double(block[i + offset]);
                const double far = double(block[i - 3 * offset]) + double(block[i + 3 * offset]);
                const std::array<double, 2> predictions = {near / 2.0, (9.0 * near - far) / 16.0};
                for (size_t algo = 0; algo < predictions.size(); ++algo) {
                    const double residual = std::abs(mid - predictions[algo]) / bound;
                    auto &values = residuals[algo][axis];
                    values[0] += residual;
                    values[1] += residual * residual;
                    values[2] += std::log2(1.0 + residual);
                    values[3] += residual > 1.0;
                    values[4] += std::min(residual, 1.0);
                }
                ++counts[axis];
            }
        }
    }
    std::array<Metrics, candidate_count> costs{};
    for (auto &algo : residuals) {
        for (size_t axis = 0; axis < 3; ++axis) {
            for (auto &value : algo[axis]) value /= std::max<size_t>(counts[axis], 1);
        }
    }
    for (int candidate = 0; candidate < candidate_count; ++candidate) {
        const auto &order = orders[candidate % order_count];
        const auto &algo = residuals[candidate / order_count];
        for (int metric = 0; metric < metric_count; ++metric) {
            // At each level the second pass predicts twice, and the third pass four times,
            // as many points as the first pass on a large uniform grid.
            costs[candidate][metric] = (algo[order[0]][metric] + 2.0 * algo[order[1]][metric] +
                                         4.0 * algo[order[2]][metric]) / 7.0;
        }
    }
    return costs;
}

Falcons::Config fixed_config(const Falcons::Config &config, int id) {
    auto fixed = config;
    fixed.cmprAlgo = Falcons::ALGO_INTERP;
    fixed.interpAlgo = id / order_count;
    fixed.interpDirection = id % order_count;
    fixed.interpAnchorStride = 32;
    return fixed;
}

struct MetricsRun {
    size_t bytes;
    double max_error;
    double rmse;
    double encode_ms;
    double decode_ms;
};

template <class T>
MetricsRun benchmark_stream(
    const Falcons::Config &config, const std::vector<T> &original, std::vector<T> &work) {
    work = original;
    size_t size = 0;
    const auto before = Clock::now();
    std::unique_ptr<char[]> stream(Falcons_compress(config, work.data(), size));
    const auto encoded = Clock::now();
    Falcons::Config decoded_config;
    std::unique_ptr<T[]> decoded(Falcons_decompress<T>(decoded_config, stream.get(), size));
    const auto end = Clock::now();
    if (decoded_config.dims != config.dims) throw std::runtime_error("decoded shape mismatch");
    double max_error = 0, squared_error = 0;
    for (size_t i = 0; i < original.size(); ++i) {
        const double error = double(original[i]) - double(decoded[i]);
        if (!std::isfinite(error)) throw std::runtime_error("nonfinite reconstruction");
        max_error = std::max(max_error, std::abs(error));
        squared_error += error * error;
    }
    if (max_error > config.absErrorBound) throw std::runtime_error("pointwise bound exceeded");
    return {size, max_error, std::sqrt(squared_error / config.num),
            std::chrono::duration<double, std::milli>(encoded - before).count(),
            std::chrono::duration<double, std::milli>(end - encoded).count()};
}

template <class T>
void probe(char **args, int argc) {
    Falcons::Config config(std::stoull(args[3]), std::stoull(args[4]), std::stoull(args[5]));
    std::ifstream input(args[2], std::ios::binary | std::ios::ate);
    std::vector<T> original(config.num);
    const auto size = static_cast<std::streamoff>(original.size() * sizeof(T));
    if (input.tellg() != size || !input.seekg(0).read(reinterpret_cast<char *>(original.data()), size)) {
        throw std::runtime_error("input shape or read error");
    }
    if (!std::all_of(original.begin(), original.end(), [](T value) { return std::isfinite(value); })) {
        throw std::runtime_error("input contains nonfinite values");
    }
    const auto bounds = std::minmax_element(original.begin(), original.end());
    const double relative_bound = std::stod(args[6]);
    if (!std::isfinite(relative_bound) || relative_bound <= 0) {
        throw std::invalid_argument("relative bound must be finite and positive");
    }
    config.absErrorBound = relative_bound * (double(*bounds.second) - double(*bounds.first));
    config.errorBoundMode = Falcons::EB_ABS;
    config.openmp = false;
    const int repeats = std::stoi(args[7]);
    if (repeats <= 0) throw std::invalid_argument("repetitions must be positive");

    if (argc == 9 && std::string(args[8]) == "paired") {
        std::vector<T> work;
        std::cout << std::setprecision(17);
        for (int pass = -1; pass < repeats; ++pass) {
            for (int j = 0; j < 2; ++j) {
                config.explore3DAxisOrder = ((j + pass + 2) % 2) != 0;
                auto result = benchmark_stream(config, original, work);
                if (pass >= 0)
                    std::cout << "PAIR," << pass << ',' << config.explore3DAxisOrder << ','
                              << result.bytes << ',' << result.max_error << ',' << result.rmse << ','
                              << result.encode_ms << ',' << result.decode_ms << '\n';
            }
        }
        return;
    }

    size_t block_size = 0;
    const auto samples = samples_for_stock_tuner(original, config, block_size);
    const auto feature_start = Clock::now();
    const auto costs = estimate_residuals(samples, block_size + 1, config.absErrorBound);
    const double features_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - feature_start).count();
    std::array<double, candidate_count> ratios{};
    std::array<double, candidate_count> sample_ms{};
    int default_id = -1;
    auto final_config = config;
    if (!samples.empty()) {
        const std::array<size_t, 3> dimensions{block_size + 1, block_size + 1, block_size + 1};
        for (int id = 0; id < candidate_count; ++id) {
            auto tuning_config = fixed_config(config, id);
            tuning_config.setDims(dimensions.begin(), dimensions.end());
            const auto before = Clock::now();
            Falcons::interp_compress_test_batch<T, 3>(
                samples, &tuning_config, 1, block_size, &ratios[id]);
            sample_ms[id] = std::chrono::duration<double, std::milli>(Clock::now() - before).count();
        }
        default_id = stock_candidates.front();
        for (int id : stock_candidates) {
            if (ratios[id] > ratios[default_id]) default_id = id;
        }
        const bool uniform_bounds = ratios[default_id] <= 8.0;
        final_config.interpAlpha = uniform_bounds ? 1.0 : 1.1;
        final_config.interpBeta = uniform_bounds ? 1.0 : 1.5;
    }

    std::vector<int> candidates{-1};
    if (argc == 9) {
        const int id = std::stoi(args[8]);
        if (id < -1 || id >= candidate_count) throw std::invalid_argument("invalid candidate id");
        if (id >= 0) candidates.push_back(id);
    } else {
        for (int id = 0; id < candidate_count; ++id) candidates.push_back(id);
    }
    std::vector<T> work;
    std::cout << std::setprecision(17) << "STOCK," << default_id << ',' << samples.size() << ','
              << final_config.interpAlpha << ',' << final_config.interpBeta << ',' << features_ms << '\n';
    for (int pass = 0; pass < repeats; ++pass) {
        for (size_t i = 0; i < candidates.size(); ++i) {
            const int id = candidates[(i + pass) % candidates.size()];
            const auto candidate = id < 0 ? config : fixed_config(final_config, id);
            const auto result = benchmark_stream(candidate, original, work);
            std::cout << "CASE," << id << ',' << pass << ',' << (id < 0 ? 0 : ratios[id]) << ','
                      << (id < 0 ? 0 : sample_ms[id]);
            for (double score : (id < 0 ? Metrics{} : costs[id])) std::cout << ',' << score;
            std::cout << ',' << result.bytes << ',' << config.absErrorBound << ','
                      << result.max_error << ',' << result.rmse << ','
                      << result.encode_ms << ',' << result.decode_ms << '\n';
        }
    }
}
}  // namespace

int main(int argc, char **argv) {
    if (argc != 8 && argc != 9) {
        std::cerr << "usage: axis_order dtype input z y x relative_bound repeats [candidate|paired]\n";
        return 2;
    }
    try {
        const std::string dtype = argv[1];
        if (dtype == "f32") probe<float>(argv, argc);
        else if (dtype == "f64") probe<double>(argv, argc);
        else throw std::invalid_argument("expected f32 or f64");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
