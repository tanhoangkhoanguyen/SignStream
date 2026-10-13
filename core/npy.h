#pragma once

#include <cstddef>
#include <ostream>
#include <span>

namespace signstream {

// Writes a C-order float32 array as .npy v1.0, byte-identical to np.save.
// Throws std::invalid_argument if shape does not match data.size().
void write_npy(std::ostream& out, std::span<const float> data,
               std::span<const std::size_t> shape);

}  // namespace signstream
