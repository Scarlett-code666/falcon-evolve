#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
#include "Falcons/api/falcons.hpp"

using Clock = std::chrono::steady_clock;

template<class T>
void evaluate(char **args) {
    Falcons::Config config(std::stoull(args[3]), std::stoull(args[4]), std::stoull(args[5]));
    std::ifstream file(args[2], std::ios::binary | std::ios::ate);
    std::vector<T> original(config.num);
    const auto bytes = static_cast<std::streamoff>(original.size() * sizeof(T));
    if (file.tellg() != bytes || !file.seekg(0).read(reinterpret_cast<char*>(original.data()), bytes))
        throw std::runtime_error("input shape or read error");
    auto bounds = std::minmax_element(original.begin(), original.end());
    config.absErrorBound = std::stod(args[6]) * (double(*bounds.second) - double(*bounds.first));
    config.errorBoundMode = Falcons::EB_ABS;
    config.openmp = false;
    auto work = original;
    size_t size = 0;
    auto start = Clock::now();
    std::unique_ptr<char[]> stream(Falcons_compress(config, work.data(), size));
    auto encoded = Clock::now();
    Falcons::Config header;
    std::unique_ptr<T[]> out(Falcons_decompress<T>(header, stream.get(), size));
    auto decoded = Clock::now();
    if (header.dims != config.dims) throw std::runtime_error("decoded shape mismatch");
    double max_error = 0, squared = 0;
    for (size_t i = 0; i < work.size(); ++i) {
        double error = double(original[i]) - double(out[i]);
        if (!std::isfinite(error)) throw std::runtime_error("nonfinite reconstruction");
        max_error = std::max(max_error, std::abs(error));
        squared += error * error;
    }
    std::cout << std::setprecision(17) << "RESULT," << size << ',' << config.absErrorBound
              << ',' << max_error << ',' << std::sqrt(squared / config.num) << ','
              << std::chrono::duration<double>(encoded-start).count() << ','
              << std::chrono::duration<double>(decoded-encoded).count() << '\n';
    if (max_error > config.absErrorBound) throw std::runtime_error("pointwise bound exceeded");
}

int main(int argc, char **argv) {
    if (argc != 7) return 2;
    try {
        if (std::string(argv[1]) == "f32") evaluate<float>(argv);
        else if (std::string(argv[1]) == "f64") evaluate<double>(argv);
        else throw std::invalid_argument("expected f32 or f64");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
