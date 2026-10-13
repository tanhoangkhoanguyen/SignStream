#include "core/npy.h"

#include <bit>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace signstream {

static_assert(std::endian::native == std::endian::little, "'<f4' data is written as-is");

void write_npy(std::ostream& out, std::span<const float> data,
               std::span<const std::size_t> shape) {
    std::size_t count = 1;
    std::string dims;  // Python tuple repr: (), (4,), (2, 3)
    for (std::size_t i = 0; i < shape.size(); ++i) {
        count *= shape[i];
        dims += (i ? ", " : "") + std::to_string(shape[i]);
    }
    if (shape.size() == 1) {
        dims += ',';
    }
    if (count != data.size()) {
        throw std::invalid_argument("write_npy: shape does not match data size");
    }
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + dims + "), }";
    // As numpy: spare room to grow axis 0 in place, then pad so magic (6) +
    // version (2) + length (2) + header + '\n' is a multiple of 64 bytes.
    if (!shape.empty()) {
        header.append(21 - std::to_string(shape[0]).size(), ' ');
    }
    header.append(64 - (11 + header.size()) % 64, ' ');
    header += '\n';

    const auto len = static_cast<std::uint16_t>(header.size());
    const char prefix[] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0,
                           static_cast<char>(len & 0xff), static_cast<char>(len >> 8)};
    out.write(prefix, sizeof(prefix));
    out << header;
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size_bytes()));
}

}  // namespace signstream
