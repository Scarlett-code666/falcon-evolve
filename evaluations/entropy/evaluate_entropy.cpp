#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "Falcons/api/falcons.hpp"

using Clock = std::chrono::steady_clock;

struct Trial {
    std::string label;
    Falcons::EntropyExperiment settings;
};

template<class T>
void evaluate(char **args, std::vector<Trial> trials, int repeats) {
    Falcons::Config config(std::stoull(args[3]), std::stoull(args[4]), std::stoull(args[5]));
    std::ifstream file(args[2], std::ios::binary | std::ios::ate);
    std::vector<T> original(config.num);
    const auto bytes = static_cast<std::streamoff>(original.size() * sizeof(T));
    if (file.tellg() != bytes || !file.seekg(0).read(reinterpret_cast<char*>(original.data()), bytes))
        throw std::runtime_error("input shape or read error");
    if (!std::all_of(original.begin(), original.end(), [](T x) { return std::isfinite(x); }))
        throw std::runtime_error("input contains nonfinite values");
    const auto limits = std::minmax_element(original.begin(), original.end());
    config.errorBoundMode = Falcons::EB_ABS;
    config.absErrorBound = std::stod(args[6]) * (double(*limits.second) - double(*limits.first));
    config.openmp = false;

    std::vector<T> work(original.size());
    std::unique_ptr<T[]> reference;
    for (int rep = -1; rep < repeats; ++rep) {
        for (size_t offset = 0; offset < trials.size(); ++offset) {
            // The warmup starts with baseline; subsequent rounds rotate the order.
            auto &trial = trials[(offset + size_t(rep + 1)) % trials.size()];
            auto settings = trial.settings;
            std::copy(original.begin(), original.end(), work.begin());
            Falcons::active_entropy_experiment = &settings;
            size_t stream_bytes = 0;
            const auto start = Clock::now();
            std::unique_ptr<char[]> stream(Falcons_compress(config, work.data(), stream_bytes));
            const auto encoded = Clock::now();
            Falcons::active_entropy_experiment = nullptr;
            Falcons::Config header;
            std::unique_ptr<T[]> out(Falcons_decompress<T>(header, stream.get(), stream_bytes));
            const auto decoded = Clock::now();
            if (header.dims != config.dims) throw std::runtime_error("decoded shape mismatch");
            double max_error = 0, squared_error = 0;
            for (size_t i = 0; i < original.size(); ++i) {
                const double error = double(original[i]) - double(out[i]);
                if (!std::isfinite(error)) throw std::runtime_error("nonfinite reconstruction");
                max_error = std::max(max_error, std::abs(error));
                squared_error += error * error;
            }
            if (max_error > config.absErrorBound) throw std::runtime_error("pointwise bound exceeded");
            if (reference && std::memcmp(reference.get(), out.get(), static_cast<size_t>(bytes)) != 0)
                throw std::runtime_error("reconstruction differed from baseline");
            if (!reference) reference = std::move(out);
            if (!settings.count) throw std::runtime_error("entropy stage did not record quantization codes");
            if (rep < 0) continue;
            std::cout << std::setprecision(17) << trial.label << ',' << rep + 1 << ','
                      << stream_bytes << ',' << config.absErrorBound << ',' << max_error << ','
                      << std::sqrt(squared_error / original.size()) << ','
                      << std::chrono::duration<double>(encoded - start).count() << ','
                      << std::chrono::duration<double>(decoded - encoded).count() << ','
                      << settings.count << ',' << settings.tans_eligible << ',' << settings.zero_fraction << ','
                      << settings.delta_zero_fraction << ',' << settings.escape_fraction << ','
                      << settings.delta_escape_fraction << ',' << settings.method_used << ','
                      << settings.delta_used << '\n';
        }
    }
}

int main(int argc, char **argv) {
    try {
        if (argc != 9 && argc != 12)
            throw std::invalid_argument("usage: evaluate_entropy f32|f64 file d0 d1 d2 relative-bound repeats matrix|verify [rle split delta]");
        const int repeats = std::stoi(argv[7]);
        if (repeats < 1) throw std::invalid_argument("repeats must be positive");
        const std::string mode = argv[8];
        std::vector<Trial> trials{{"baseline", {}}};
        if (mode == "matrix" && argc == 9) {
            for (int method = 0; method < 3; ++method) {
                for (int delta = 0; delta < 2; ++delta) {
                    Falcons::EntropyExperiment settings;
                    settings.force_method = method;
                    settings.force_delta = delta != 0;
                    trials.push_back({std::to_string(method) + std::to_string(delta), settings});
                }
            }
        } else if (mode == "verify" && argc == 12) {
            Falcons::EntropyExperiment settings;
            settings.policy = true;
            settings.rle_threshold = std::stod(argv[9]);
            settings.split_threshold = std::stod(argv[10]);
            settings.delta_threshold = std::stod(argv[11]);
            trials.push_back({"selected", settings});
        } else {
            throw std::invalid_argument("invalid experiment mode");
        }
        const std::string dtype = argv[1];
        if (dtype == "f32") evaluate<float>(argv, trials, repeats);
        else if (dtype == "f64") evaluate<double>(argv, trials, repeats);
        else throw std::invalid_argument("expected f32 or f64");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
