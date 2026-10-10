// Smoke test for the OpenCV build: video decode (ffmpeg) and webcam capture.
//
//   hello_cv <video>            print resolution, fps and frame counts
//   hello_cv --camera [index]   grab one webcam frame and show it

#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

#include <cstdio>
#include <string>

namespace {

int probe_video(const std::string& path) {
    cv::VideoCapture cap(path, cv::CAP_FFMPEG);
    if (!cap.isOpened()) {
        std::fprintf(stderr, "error: cannot open video %s\n", path.c_str());
        return 1;
    }

    const int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    const double fps = cap.get(cv::CAP_PROP_FPS);
    // Container metadata; can be wrong for VFR or badly muxed files.
    const auto reported = static_cast<long long>(cap.get(cv::CAP_PROP_FRAME_COUNT));

    // Ground truth: decode every frame.
    long long decoded = 0;
    cv::Mat frame;
    while (cap.read(frame)) {
        ++decoded;
    }

    std::printf("resolution: %dx%d\n", width, height);
    std::printf("fps: %.2f\n", fps);
    std::printf("frames_reported: %lld\n", reported);
    std::printf("frames_decoded: %lld\n", decoded);
    if (reported != decoded) {
        std::fprintf(stderr, "warning: reported frame count differs from decoded\n");
    }
    return decoded > 0 ? 0 : 1;
}

int show_camera_frame(int index) {
    cv::VideoCapture cap(index);
    if (!cap.isOpened()) {
        std::fprintf(stderr, "error: cannot open camera %d\n", index);
        return 1;
    }

    // The first frames after opening are often black while exposure settles.
    cv::Mat frame;
    for (int i = 0; i < 10; ++i) {
        if (!cap.read(frame)) {
            std::fprintf(stderr, "error: camera %d returned no frame\n", index);
            return 1;
        }
    }

    std::printf("camera %d: %dx%d\n", index, frame.cols, frame.rows);
    cv::imshow("hello_cv", frame);
    std::printf("press any key in the window to exit\n");
    std::fflush(stdout);  // stdout is buffered when piped; show text before blocking
    cv::waitKey(0);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--camera") {
        const int index = argc >= 3 ? std::stoi(argv[2]) : 0;
        return show_camera_frame(index);
    }
    if (argc == 2) {
        return probe_video(argv[1]);
    }
    std::fprintf(stderr, "usage: hello_cv <video> | hello_cv --camera [index]\n");
    return 2;
}
