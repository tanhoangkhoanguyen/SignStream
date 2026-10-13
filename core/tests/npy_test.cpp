#include "core/npy.h"

#include <gtest/gtest.h>

#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace signstream {
namespace {

std::string npy(const std::vector<float>& data, const std::vector<std::size_t>& shape) {
    std::ostringstream out(std::ios::binary);
    write_npy(out, data, shape);
    return out.str();
}

// What np.save writes for float32 (numpy 2.x): magic, v1.0, header length
// (little-endian uint16), then the dict padded with spaces and '\n'.
std::string numpy_header(const std::string& dict, std::size_t spaces, char len = 118) {
    return std::string("\x93NUMPY\x01\x00", 8) + len + '\0' + dict + std::string(spaces, ' ') +
           "\n";
}

TEST(Npy, HeaderMatchesNumpy) {
    const std::string prefix = "{'descr': '<f4', 'fortran_order': False, 'shape': ";
    EXPECT_EQ(npy(std::vector<float>(6), {2, 3}).substr(0, 128),
              numpy_header(prefix + "(2, 3), }", 58));
    EXPECT_EQ(npy(std::vector<float>(4), {4}).substr(0, 128),
              numpy_header(prefix + "(4,), }", 60));
    EXPECT_EQ(npy({}, {0, 2, 21, 4}), numpy_header(prefix + "(0, 2, 21, 4), }", 51));
    EXPECT_EQ(npy({7.0f}, {}).substr(0, 128), numpy_header(prefix + "(), }", 62));
    // The growth room for axis 0 pushes this one past 128 bytes.
    EXPECT_EQ(npy({}, {0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 10, 10}),
              numpy_header(prefix + "(0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 10, 10), }", 84,
                           static_cast<char>(182)));
}

TEST(Npy, DataFollowsHeaderAsRawFloat32) {
    const std::vector<float> data = {1.5f, -2.0f, 0.0f, 3.25f, 1e-7f, -0.0f};
    const std::string bytes = npy(data, {2, 3});
    ASSERT_EQ(bytes.size(), 128 + data.size() * sizeof(float));
    EXPECT_EQ(std::memcmp(bytes.data() + 128, data.data(), data.size() * sizeof(float)), 0);
}

TEST(Npy, ShapeMismatchThrows) {
    std::ostringstream out;
    const std::vector<float> data(5);
    const std::vector<std::size_t> shape = {2, 3};
    EXPECT_THROW(write_npy(out, data, shape), std::invalid_argument);
}

}  // namespace
}  // namespace signstream
