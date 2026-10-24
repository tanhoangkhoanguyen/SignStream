#include "signstream/io/npy.h"

#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

NpyArray read_npy(std::istream& in) {
    char prefix[10];
    if (!in.read(prefix, sizeof(prefix)) || std::memcmp(prefix, "\x93NUMPY\x01\x00", 8) != 0) {
        throw std::runtime_error("read_npy: not a .npy v1.0 file");
    }
    std::string header(static_cast<unsigned char>(prefix[8]) |
                           static_cast<unsigned char>(prefix[9]) << 8, '\0');
    in.read(header.data(), static_cast<std::streamsize>(header.size()));
    const auto shape_at = header.find("'shape': (");
    if (!in || header.find("'descr': '<f4'") == std::string::npos ||
        header.find("'fortran_order': False") == std::string::npos ||
        shape_at == std::string::npos) {
        throw std::runtime_error("read_npy: expected little-endian float32 in C order");
    }

    NpyArray arr;
    std::size_t count = 1;
    for (const char* p = header.c_str() + shape_at + 10; *p != ')';) {  // "2, 3" or "4,"
        char* end;
        arr.shape.push_back(std::strtoull(p, &end, 10));
        if (end == p) {
            throw std::runtime_error("read_npy: bad shape in header");
        }
        count *= arr.shape.back();
        p = end + std::strspn(end, ", ");
    }
    arr.data.resize(count);
    if (!in.read(reinterpret_cast<char*>(arr.data.data()),
                 static_cast<std::streamsize>(count * sizeof(float)))) {
        throw std::runtime_error("read_npy: file ends before the data does");
    }
    return arr;
}

}  // namespace signstream
