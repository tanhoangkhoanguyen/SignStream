#include "signstream/pipeline/combo.h"

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace signstream {
namespace {

// What shows for each fired label, "" for nothing.
std::vector<std::string> run(ComboDecoder& d, std::vector<std::string_view> fired) {
    std::vector<std::string> out;
    for (const std::string_view label : fired) {
        std::size_t i = 0;
        while (kLabels[i] != label) {
            ++i;
        }
        out.emplace_back(d.add(i).value_or(""));
    }
    return out;
}

using Shown = std::vector<std::string>;

TEST(ComboDecoder, SignsShowAtOnce) {
    ComboDecoder d;
    EXPECT_EQ(run(d, {"nue", "nue", "malevolent_shrine"}), (Shown{"nue", "nue", "malevolent_shrine"}));
}

// Any order, a part repeated, no time limit.
TEST(ComboDecoder, PartsInAnyOrder) {
    ComboDecoder d;
    EXPECT_EQ(run(d, {"yuta", "uro", "uro", "ishigori"}), (Shown{"", "", "", "triple_domain"}));
    EXPECT_EQ(run(d, {"mahito_lower", "mahito_upper"}), (Shown{"", "self_embodiment"}));
}

// A sign outside the combo drops the kept parts and shows; so does a part of
// the other combo, which is kept instead.
TEST(ComboDecoder, AnotherSignDropsTheKeptParts) {
    ComboDecoder d;
    EXPECT_EQ(run(d, {"uro", "ishigori", "nue", "yuta"}), (Shown{"", "", "nue", ""}));
    EXPECT_EQ(run(d, {"mahito_upper", "uro", "ishigori"}), (Shown{"", "", ""}));
    EXPECT_EQ(run(d, {"mahito_lower", "mahito_upper"}), (Shown{"", "self_embodiment"}));
}

// A fired combo uses its parts up.
TEST(ComboDecoder, PartsAreUsedUp) {
    ComboDecoder d;
    EXPECT_EQ(run(d, {"mahito_upper", "mahito_lower", "mahito_lower"}), (Shown{"", "self_embodiment", ""}));
}

}  // namespace
}  // namespace signstream
