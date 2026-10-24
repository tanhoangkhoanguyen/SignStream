#pragma once

#include <cstddef>
#include <istream>
#include <ostream>
#include <span>
#include <vector>

namespace signstream {

// Writes a C-order float32 array as .npy v1.0, byte-identical to np.save.
// Throws std::invalid_argument if shape does not match data.size().
void write_npy(std::ostream& out, std::span<const float> data,
               std::span<const std::size_t> shape);

struct NpyArray {
    std::vector<std::size_t> shape;
    std::vector<float> data;  // C order
};

// Reads a .npy v1.0 little-endian float32 C-order array (what np.save writes
// for float32). Throws std::runtime_error on anything else or a short file.
NpyArray read_npy(std::istream& in);

}  // namespace signstream
