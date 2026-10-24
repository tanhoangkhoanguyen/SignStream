#include "signstream/io/npy.h"

#include <gtest/gtest.h>

#include <cstring>
#include <fstream>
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

NpyArray read(const std::string& bytes) {
    std::istringstream in(bytes, std::ios::binary);
    return read_npy(in);
}

TEST(Npy, RoundTrip) {
    for (const std::vector<std::size_t>& shape :
         {std::vector<std::size_t>{2, 3}, {4}, {0, 2, 21, 4}, {}, {3, 1, 2}}) {
        std::size_t count = 1;
        for (const std::size_t d : shape) {
            count *= d;
        }
        std::vector<float> data(count);
        for (std::size_t i = 0; i < count; ++i) {
            data[i] = 0.5f * static_cast<float>(i) - 1.0f;
        }
        const NpyArray arr = read(npy(data, shape));
        EXPECT_EQ(arr.shape, shape);
        EXPECT_EQ(arr.data, data);
    }
}

TEST(Npy, ReadsFileWrittenByNumpy) {
    std::ifstream in(SIGNSTREAM_SOURCE_DIR "/python/tests/golden/normalize_in.npy",
                     std::ios::binary);
    ASSERT_TRUE(in);
    const NpyArray arr = read_npy(in);
    EXPECT_EQ(arr.shape, (std::vector<std::size_t>{16, 2, 21, 4}));
    ASSERT_EQ(arr.data.size(), 16u * 2 * 21 * 4);
    // golden[0, 0, 0] and golden[-1, 1, 20, 3] as printed by numpy.
    EXPECT_EQ(std::vector<float>(arr.data.begin(), arr.data.begin() + 4),
              (std::vector<float>{0x1.b821aep+7f, 0x1.b7e2a4p+7f, 0x1.d9bf86p+3f, 1.0f}));
    EXPECT_EQ(arr.data.back(), 1.0f);
}

TEST(Npy, RejectsOtherFormats) {
    const std::string good = npy({1, 2}, {2});
    std::string bad_magic = good, f8 = good, fortran = good, bad_shape = good;
    bad_magic[1] = 'X';
    f8.replace(f8.find("<f4"), 3, "<f8");
    fortran.replace(fortran.find("False"), 5, "True ");
    bad_shape.replace(bad_shape.find("(2,)"), 4, "(x,)");
    for (const std::string& bytes :
         {bad_magic, f8, fortran, bad_shape, good.substr(0, good.size() - 1)}) {
        EXPECT_THROW(read(bytes), std::runtime_error);
    }
}

}  // namespace
}  // namespace signstream
