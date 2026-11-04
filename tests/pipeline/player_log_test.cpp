#include "signstream/pipeline/player_log.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

namespace signstream {
namespace {

namespace fs = std::filesystem;

std::vector<PlayerFrame> players(std::initializer_list<int> ids) {
    std::vector<PlayerFrame> out;
    for (const int id : ids) {
        out.push_back({id, 0, {}, {}});
    }
    return out;
}

// Player 1 lost and found again as player 3: an ID switch, 4 ids for 3 people.
TEST(PlayerLog, LogsPlayersJoiningAndLeaving) {
    PlayerLog log;
    log.add(0.5, players({0, 1}));
    log.add(0.6, players({1, 0}));  // same players, other order: nothing
    log.add(0.7, players({0, 2}));
    log.add(0.8, players({0, 2, 3}));
    log.add(0.9, {});
    EXPECT_EQ(log.joined(), 4u);
    const fs::path csv = fs::temp_directory_path() / "signstream_players" / "run.csv";
    log.write(csv);
    std::ifstream in(csv);
    std::stringstream text;
    text << in.rdbuf();
    in.close();
    fs::remove_all(csv.parent_path());
    EXPECT_EQ(text.str(),
              "t_s,event,id\n"
              "0.5,joined,0\n0.5,joined,1\n"
              "0.7,joined,2\n0.7,left,1\n"
              "0.8,joined,3\n"
              "0.9,left,0\n0.9,left,2\n0.9,left,3\n");
}

}  // namespace
}  // namespace signstream
