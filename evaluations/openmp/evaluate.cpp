#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "Falcons/api/falcons.hpp"
#include "Falcons/compressor/OpenMPEvaluation.hpp"

#ifndef _OPENMP
#error "The evaluator must be compiled with OpenMP enabled"
#endif

using Clock = std::chrono::steady_clock;
using Falcons::omp_evaluation::Decode;
using Falcons::omp_evaluation::Encode;
using Falcons::omp_evaluation::Plans;

struct Measurement {
    size_t bytes;
    double encode_seconds;
    double decode_seconds;
    int stream_threads;
};

template <class T>
void evaluate(char **args, Plans candidate, int repeats, int threads, bool tuned, bool reverse) {
    Falcons::Config config(std::stoull(args[3]), std::stoull(args[4]), std::stoull(args[5]));
    const double epsilon = std::stod(args[6]);
    if (!std::isfinite(epsilon) || epsilon <= 0)
        throw std::invalid_argument("expected a positive relative tolerance");

    const size_t input_bytes = config.num * sizeof(T);
    std::ifstream file(args[2], std::ios::binary | std::ios::ate);
    std::vector<T> original(config.num);
    if (file.tellg() != static_cast<std::streamoff>(input_bytes) ||
        !file.seekg(0).read(reinterpret_cast<char *>(original.data()), input_bytes))
        throw std::runtime_error("could not read the field at its specified shape");
    if (!std::all_of(original.begin(), original.end(), [](T value) { return std::isfinite(value); }))
        throw std::runtime_error("field contains non-finite values");
    const auto range = std::minmax_element(original.begin(), original.end());
    config.cmprAlgo = tuned ? Falcons::ALGO_INTERP_LORENZO : Falcons::ALGO_INTERP;
    config.errorBoundMode = Falcons::EB_ABS;
    config.absErrorBound = epsilon * (double(*range.second) - double(*range.first));
    config.openmp = true;

    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    const size_t capacity = Falcons::Falcons_compress_size_bound<T>(config);
    std::vector<T> work(config.num);
    std::vector<T> decoded(config.num);
    std::vector<char> stream(capacity);
    auto run = [&](Plans plans) {
        Falcons::omp_evaluation::plans = plans;
        std::copy(original.begin(), original.end(), work.begin());
        const auto start = Clock::now();
        const size_t bytes = Falcons_compress(config, work.data(), stream.data(), stream.size());
        const auto encoded = Clock::now();
        Falcons::Config header;
        T *current = decoded.data();
        Falcons_decompress<T>(header, stream.data(), bytes, current);
        const auto ended = Clock::now();
        if (header.dims != config.dims || current != decoded.data())
            throw std::runtime_error("unexpected stream shape or destination");

        int stream_threads = 1;
        if (header.openmp && header.cmprAlgo == Falcons::ALGO_INTERP) {
            const auto offset = static_cast<unsigned char>(stream[0]);
            if (bytes < offset + sizeof(stream_threads))
                throw std::runtime_error("missing stream thread count");
            std::memcpy(&stream_threads, stream.data() + offset, sizeof(stream_threads));
            if (stream_threads != threads)
                throw std::runtime_error("interpolation used an unexpected number of threads");
        }
        return Measurement{
            bytes,
            std::chrono::duration<double>(encoded - start).count(),
            std::chrono::duration<double>(ended - encoded).count(),
            stream_threads,
        };
    };

    const auto baseline = run({});
    const std::vector<T> reference = decoded;
    const std::vector<char> reference_stream(stream.begin(), stream.begin() + baseline.bytes);
    auto assert_equivalent = [&](const Measurement &value) {
        if (value.bytes != baseline.bytes || value.stream_threads != baseline.stream_threads ||
            std::memcmp(reference_stream.data(), stream.data(), baseline.bytes) != 0 ||
            std::memcmp(reference.data(), decoded.data(), input_bytes) != 0)
            throw std::runtime_error("stream or reconstruction differs from baseline");
    };
    assert_equivalent(run(candidate));

    double max_error = 0;
    double squared_error = 0;
    for (size_t i = 0; i < original.size(); ++i) {
        const double error = double(original[i]) - double(reference[i]);
        if (!std::isfinite(error)) throw std::runtime_error("non-finite reconstruction");
        max_error = std::max(max_error, std::abs(error));
        squared_error += error * error;
    }
    if (max_error > config.absErrorBound)
        throw std::runtime_error("pointwise absolute error bound exceeded");

    std::cout << std::setprecision(17)
              << "VERIFY," << input_bytes << ',' << baseline.bytes << ','
              << config.absErrorBound << ',' << max_error << ','
              << std::sqrt(squared_error / config.num) << ',' << baseline.stream_threads << '\n';

    auto print = [](int pair, const char *variant, const Measurement &result) {
        std::cout << "TIME," << pair << ',' << variant << ','
                  << result.encode_seconds << ',' << result.decode_seconds << '\n';
    };
    for (int pair = 0; pair < repeats; ++pair) {
        if ((pair % 2 == 1) != reverse) {
            const auto proposed = run(candidate);
            assert_equivalent(proposed);
            const auto original = run({});
            assert_equivalent(original);
            print(pair, "candidate", proposed);
            print(pair, "baseline", original);
        } else {
            const auto original = run({});
            assert_equivalent(original);
            const auto proposed = run(candidate);
            assert_equivalent(proposed);
            print(pair, "baseline", original);
            print(pair, "candidate", proposed);
        }
    }
}

int main(int argc, char **args) {
    try {
        if (argc != 13) {
            std::cerr << "usage: evaluate_openmp dtype path d0 d1 d2 epsilon threads encode decode repeats fixed|tuned forward|reverse\n";
            return 2;
        }
        const int threads = std::stoi(args[7]);
        const int encode = std::stoi(args[8]);
        const int decode = std::stoi(args[9]);
        const int repeats = std::stoi(args[10]);
        const std::string mode = args[11];
        const std::string order = args[12];
        if (threads < 1 || encode < 0 || encode > 5 || decode < 0 || decode > 4 || repeats < 1 ||
            (mode != "fixed" && mode != "tuned") || (order != "forward" && order != "reverse"))
            throw std::invalid_argument("invalid benchmark configuration");
        if (threads > omp_get_num_procs())
            throw std::invalid_argument("requested workers exceed the available OpenMP processors");

        const Plans plans{static_cast<Encode>(encode), static_cast<Decode>(decode)};
        const std::string dtype = args[1];
        if (dtype == "f32") evaluate<float>(args, plans, repeats, threads, mode == "tuned", order == "reverse");
        else if (dtype == "f64") evaluate<double>(args, plans, repeats, threads, mode == "tuned", order == "reverse");
        else throw std::invalid_argument("expected f32 or f64");
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
