// CPU unit tests for the tracker and stop-line logic (no GPU needed).
// Run: ctest --output-on-failure   (or ./test_logic)

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "tracking/iou_tracker.hpp"
#include "violations/red_light.hpp"

namespace {

int g_failures = 0;

#define EXPECT(cond)                                                           \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAILED %s:%d  %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

sc::Detection det(float x, float y, float w = 40, float h = 30, int cls = 2) {
    return {x, y, x + w, y + h, 0.9f, cls};
}

void test_iou() {
    EXPECT(sc::iou({0, 0, 10, 10}, {0, 0, 10, 10}) > 0.999f);
    EXPECT(sc::iou({0, 0, 10, 10}, {20, 20, 5, 5}) == 0.f);
    const float half = sc::iou({0, 0, 10, 10}, {5, 0, 10, 10});  // 50 / 150
    EXPECT(half > 0.33f && half < 0.34f);
}

void test_tracker_keeps_id() {
    sc::IouTracker tr(0.3f, 5, 2);
    tr.update({det(100, 100)});
    const int id = tr.tracks().at(0).id;
    for (int i = 1; i <= 10; ++i) tr.update({det(100, 100 + i * 3.f)});  // moves slowly
    EXPECT(tr.tracks().size() == 1);
    EXPECT(tr.tracks()[0].id == id);
    EXPECT(tr.tracks()[0].hits == 11);
}

void test_tracker_drops_lost() {
    sc::IouTracker tr(0.3f, 3, 1);
    tr.update({det(10, 10)});
    for (int i = 0; i < 4; ++i) tr.update({});
    EXPECT(tr.tracks().empty());
}

void test_two_objects() {
    sc::IouTracker tr(0.3f, 5, 1);
    tr.update({det(10, 10), det(300, 10)});
    tr.update({det(300, 14), det(10, 14)});  // order swapped
    EXPECT(tr.tracks().size() == 2);
    EXPECT(tr.tracks()[0].box.x < 50 && tr.tracks()[1].box.x > 250);
}

// Horizontal stop line at y = 200 from x = 0..400; cars wait BELOW it
// (approach side y > 200) and drive UP the image.
void test_tracker_reset_keeps_counting_ids() {
    sc::IouTracker tr(0.3f, 5, 1);
    tr.update({det(10, 10)});
    const int first_id = tr.tracks().at(0).id;
    tr.reset();
    EXPECT(tr.tracks().empty());
    tr.update({det(10, 10)});  // same place after a video loop
    EXPECT(tr.tracks().size() == 1 && tr.tracks()[0].id > first_id);
}

void test_stop_line_side() {
    sc::StopLineMonitor m({0, 200}, {400, 200}, {200, 300});
    EXPECT(m.side({100, 250}) == +1);
    EXPECT(m.side({100, 150}) == -1);
    EXPECT(m.within_segment({200, 100}));
    EXPECT(!m.within_segment({600, 100}));
}

int run_crossing(sc::LightState light, bool yellow_rule = false) {
    sc::StopLineMonitor m({0, 200}, {400, 200}, {200, 300});
    sc::IouTracker tr(0.3f, 5, 2);
    int violations = 0;
    // Box bottom goes from y = 260 to y = 140 in steps of 10 (crosses 200).
    for (int f = 0; f < 13; ++f) {
        const float bottom = 260.f - f * 10.f;
        auto& tracks = tr.update({det(150, bottom - 30)});
        violations += static_cast<int>(
            m.update(tracks, tr.min_hits(), light, yellow_rule, f, f / 25.0).size());
    }
    EXPECT(m.total_crossings() == 1);
    return violations;
}

void test_violation_rules() {
    EXPECT(run_crossing(sc::LightState::Red) == 1);
    EXPECT(run_crossing(sc::LightState::Green) == 0);
    EXPECT(run_crossing(sc::LightState::Yellow) == 0);
    EXPECT(run_crossing(sc::LightState::Yellow, true) == 1);
    EXPECT(run_crossing(sc::LightState::Unknown) == 0);
}

void test_wrong_direction_is_not_crossing() {
    // Vehicle moving DOWN (from far side to approach side) must not count.
    sc::StopLineMonitor m({0, 200}, {400, 200}, {200, 300});
    sc::IouTracker tr(0.3f, 5, 1);
    for (int f = 0; f < 13; ++f) {
        auto& tracks = tr.update({det(150, 140.f + f * 10.f - 30)});
        m.update(tracks, tr.min_hits(), sc::LightState::Red, false, f, 0);
    }
    EXPECT(m.total_crossings() == 0);
}

void test_config_roundtrip() {
    sc::AppConfig a;
    a.video = "x.mp4";
    a.has_stop_line = true;
    a.stop_a = {1, 2};
    a.stop_b = {300, 4};
    a.approach_point = {150, 90};
    a.has_light_roi = true;
    a.light_roi = {10, 20, 30, 40};
    a.classes = {2, 3};
    std::string err;
    const std::string path = "test_config_roundtrip.yaml";
    EXPECT(sc::save_config(path, a, err));
    sc::AppConfig b;
    EXPECT(sc::load_config(path, b, err));
    EXPECT(b.video == "x.mp4");
    EXPECT(b.has_stop_line && b.stop_b.x == 300.f);
    EXPECT(b.has_light_roi && b.light_roi.height == 40);
    EXPECT(b.classes.size() == 2 && b.classes[1] == 3);
    std::remove(path.c_str());
}

}  // namespace

int main() {
    test_iou();
    test_tracker_keeps_id();
    test_tracker_drops_lost();
    test_two_objects();
    test_tracker_reset_keeps_counting_ids();
    test_stop_line_side();
    test_violation_rules();
    test_wrong_direction_is_not_crossing();
    test_config_roundtrip();
    if (g_failures == 0) std::printf("All logic tests passed.\n");
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
