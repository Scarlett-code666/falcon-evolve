#ifndef Falcons_OPENMP_EVALUATION_HPP
#define Falcons_OPENMP_EVALUATION_HPP

#include <exception>
#include <vector>

namespace Falcons::omp_evaluation {

enum class Encode {
    baseline, serial_copy, shared_team, balanced_copy, shared_balanced_copy, shared_serial_copy,
};

enum class Decode {
    baseline, shared_team, last_first, half_workers, serial,
};

struct Plans {
    Encode encode = Encode::baseline;
    Decode decode = Decode::baseline;
};

// Only the experimental benchmark enables these hooks. Configure the caller's
// thread before entering the normal public compression and decompression APIs.
inline thread_local Plans plans;

inline void rethrow_first(const std::vector<std::exception_ptr> &errors) {
    for (const auto &error : errors) {
        if (error) std::rethrow_exception(error);
    }
}

template <class EncodeBlock, class PrepareCopy, class CopyBlock, class CopyRange>
void encode(Encode plan, int blocks, EncodeBlock encode_block, PrepareCopy prepare_copy,
            CopyBlock copy_block, CopyRange copy_range) {
    std::vector<std::exception_ptr> errors(blocks);
    auto encode_one = [&](int block) {
        try { encode_block(block); }
        catch (...) { errors[block] = std::current_exception(); }
    };
    auto finish_header = [&] {
        rethrow_first(errors);
        prepare_copy();
    };
    const bool serial_in_team = plan == Encode::shared_serial_copy;
    const bool shared = plan == Encode::shared_team || plan == Encode::shared_balanced_copy || serial_in_team;
    const bool balanced = plan == Encode::balanced_copy || plan == Encode::shared_balanced_copy;
    auto copy = [&](int block) {
        if (balanced) copy_range(block);
        else copy_block(block);
    };

    if (shared) {
        std::exception_ptr header_error;
        #pragma omp parallel num_threads(blocks)
        {
            #pragma omp for schedule(static)
            for (int block = 0; block < blocks; ++block) encode_one(block);
            #pragma omp single
            {
                try {
                    finish_header();
                    if (serial_in_team) {
                        for (int block = 0; block < blocks; ++block) copy_block(block);
                    }
                }
                catch (...) { header_error = std::current_exception(); }
            }
            if (!serial_in_team) {
                #pragma omp for schedule(static)
                for (int block = 0; block < blocks; ++block) {
                    if (!header_error) copy(block);
                }
            }
        }
        if (header_error) std::rethrow_exception(header_error);
        return;
    }

    #pragma omp parallel for num_threads(blocks) schedule(static)
    for (int block = 0; block < blocks; ++block) encode_one(block);
    finish_header();
    const bool parallel_copy = plan != Encode::serial_copy;
    #pragma omp parallel for if(parallel_copy) num_threads(blocks) schedule(static)
    for (int block = 0; block < blocks; ++block) copy(block);
}

template <class Inflate, class ReadMetadata, class DecodeBlock>
void decode(Decode plan, int blocks, std::vector<std::exception_ptr> &errors,
            Inflate inflate, ReadMetadata read_metadata, DecodeBlock decode_block) {
    auto inflate_one = [&](int block) {
        try { inflate(block); }
        catch (...) { errors[block] = std::current_exception(); }
    };
    auto decode_one = [&](int block) {
        try { decode_block(block); }
        catch (...) { errors[block] = std::current_exception(); }
    };

    if (plan == Decode::last_first) {
        // Shared interpolation metadata is stored in the last block. Read it
        // first so each other block's two decoding stages can run back-to-back.
        const int last = blocks - 1;
        inflate(last);
        read_metadata();
        #pragma omp parallel for num_threads(blocks) schedule(static)
        for (int block = 0; block < blocks; ++block) {
            if (block != last) inflate_one(block);
            if (!errors[block]) decode_one(block);
        }
    } else if (plan == Decode::shared_team) {
        std::exception_ptr metadata_error;
        #pragma omp parallel num_threads(blocks)
        {
            #pragma omp for schedule(static)
            for (int block = 0; block < blocks; ++block) inflate_one(block);
            #pragma omp single
            {
                try {
                    rethrow_first(errors);
                    read_metadata();
                } catch (...) {
                    metadata_error = std::current_exception();
                }
            }
            #pragma omp for schedule(static)
            for (int block = 0; block < blocks; ++block) {
                if (!metadata_error) decode_one(block);
            }
        }
        if (metadata_error) std::rethrow_exception(metadata_error);
    } else if (plan == Decode::serial) {
        const int last = blocks - 1;
        inflate(last);
        read_metadata();
        for (int block = 0; block < blocks; ++block) {
            if (block != last) inflate(block);
            decode_block(block);
        }
    } else {
        const int workers = (blocks + 1) / 2;
        #pragma omp parallel for if(workers > 1) num_threads(workers) schedule(static)
        for (int block = 0; block < blocks; ++block) inflate_one(block);
        rethrow_first(errors);
        read_metadata();
        #pragma omp parallel for if(workers > 1) num_threads(workers) schedule(static)
        for (int block = 0; block < blocks; ++block) decode_one(block);
    }
    rethrow_first(errors);
}

}  // namespace Falcons::omp_evaluation
#endif
