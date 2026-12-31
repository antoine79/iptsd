// SPDX-License-Identifier: GPL-2.0-or-later

// Tests for bridging a finger across rows stuck at the end of the range. The main layout is the
// Surface Book 2 13" (IPTS EDS1) touchscreen, whose rows 30 to 33 read raw 0 at the end of
// December 2026; another is the Surface Pro 5 recording shared in linux-surface/iptsd#230.

#include <common/types.hpp>
#include <contacts/config.hpp>
#include <contacts/contact.hpp>
#include <contacts/finder.hpp>

#include <spdlog/spdlog.h>

#include <array>
#include <cstdlib>
#include <exception>
#include <optional>
#include <vector>

namespace {

using namespace iptsd;
using namespace iptsd::contacts;

constexpr f64 Rest = 74.0 / 255.0;
constexpr f64 Max = 1.0;

constexpr usize Bridge = 16;

// A light fingertip recorded on 18 Dec 2026 (frame 7985 of the touch test), rise over rest.
constexpr std::array<std::array<f64, 5>, 4> Fingertip {{
	{4, 13, 13, 5, 1},
	{2, 67, 85, 11, 0},
	{4, 36, 55, 5, 0},
	{1, 5, 4, 0, 0},
}};

// A thumb pressed flat: wider and taller than the fingertip.
constexpr std::array<std::array<f64, 6>, 7> Thumb {{
	{0, 10, 20, 20, 10, 0},
	{10, 40, 70, 70, 40, 10},
	{20, 70, 110, 110, 70, 20},
	{25, 80, 130, 130, 80, 25},
	{20, 70, 110, 110, 70, 20},
	{10, 40, 70, 70, 40, 10},
	{0, 10, 20, 20, 10, 0},
}};

// A heatmap size with rows stuck at the end of the range, whole or in some columns.
struct Layout {
	Eigen::Index rows = 48;
	Eigen::Index cols = 72;
	Eigen::Index first = 30; // first stuck row
	Eigen::Index count = 4;  // number of stuck rows
	Eigen::Index partial_row = -1;
	Eigen::Index partial_first = 0; // first and number of stuck cells of partial_row
	Eigen::Index partial_count = 0;
};

const Layout SurfaceBook2 {};

// The Surface Pro 5 of #230: 44 x 64, rows 30 to 32 stuck, and 17 cells of row 35.
const Layout SurfacePro5 {44, 64, 30, 3, 35, 25, 17};

bool check(const bool ok, const char *what)
{
	if (ok)
		spdlog::info("PASS: {}", what);
	else
		spdlog::error("FAIL: {}", what);

	return ok;
}

Finder<f64> make_finder(const usize bridge)
{
	Config<f64> config {};
	config.detection.normalize = true;
	config.detection.neutral_value_algorithm = detection::neutral::Algorithm::ADAPTIVE;
	config.detection.activation_threshold = 40.0 / 255.0;
	config.detection.deactivation_threshold = 36.0 / 255.0;
	config.detection.neutral_value_backoff = 16;
	config.bridge_frames = bridge;
	return Finder<f64> {config};
}

bool stuck(const Layout &l, const Eigen::Index y, const Eigen::Index x)
{
	if (y >= l.first && y < l.first + l.count)
		return true;

	return y == l.partial_row && x >= l.partial_first && x < l.partial_first + l.partial_count;
}

// The resting heatmap of a layout, with a shape (twice the recorded rise for the fingertip) whose
// top left cell is (x0, y0), unless y0 is negative. Stuck cells stay at the end of the range.
template <usize H, usize W>
Image<f64> frame(const Layout &l, const std::array<std::array<f64, W>, H> &shape,
                 const Eigen::Index x0, const Eigen::Index y0, const f64 scale = 2.0)
{
	Image<f64> img = Image<f64>::Constant(l.rows, l.cols, Rest);

	for (Eigen::Index y = 0; y < l.rows; y++) {
		for (Eigen::Index x = 0; x < l.cols; x++) {
			if (stuck(l, y, x))
				img(y, x) = Max;
		}
	}

	if (y0 < 0)
		return img;

	for (usize y = 0; y < H; y++) {
		for (usize x = 0; x < W; x++) {
			const Eigen::Index row = y0 + casts::to_eigen(y);
			const Eigen::Index col = x0 + casts::to_eigen(x);

			if (!stuck(l, row, col))
				img(row, col) += scale * shape.at(y).at(x) / 255.0;
		}
	}

	return img;
}

Image<f64> resting(const Layout &l)
{
	return frame(l, Fingertip, 0, -1);
}

Image<f64> fingertip(const Layout &l, const Eigen::Index x0, const Eigen::Index y0)
{
	return frame(l, Fingertip, x0, y0);
}

std::vector<Contact<f64>> find(Finder<f64> &finder, const Image<f64> &img)
{
	std::vector<Contact<f64>> contacts {};
	finder.find(img, contacts);
	return contacts;
}

void rest(Finder<f64> &finder, const Layout &l)
{
	for (int i = 0; i < 100; i++)
		find(finder, resting(l));
}

// Drags the fingertip at column 30 from row `from` down to row `to`, one row every two frames,
// and checks it is one touch in every frame.
bool drag_is_one_touch(const Layout &l, const usize bridge, const Eigen::Index from,
                       const Eigen::Index to)
{
	auto finder = make_finder(bridge);
	rest(finder, l);

	std::optional<usize> first {};
	usize missed = 0;
	usize switched = 0;

	for (Eigen::Index y0 = from; y0 <= to; y0++) {
		for (int i = 0; i < 2; i++) {
			const auto contacts = find(finder, fingertip(l, 30, y0));

			if (contacts.size() != 1) {
				missed++;
				continue;
			}

			if (!first.has_value())
				first = contacts.front().index;
			else if (contacts.front().index != first)
				switched++;
		}
	}

	spdlog::info("{} frames without the finger, {} frames with another index", missed, switched);
	return missed == 0 && switched == 0;
}

// The finger is lost for a few frames while it crosses the stuck rows: it must stay one touch.
bool finger_crossing_stuck_rows_stays_one_touch()
{
	return check(drag_is_one_touch(SurfaceBook2, Bridge, 18, 40),
	             "a finger dragged across stuck rows stays one touch in every frame");
}

// A band of 10 stuck rows: the finger reappears farther away than across a narrow band.
bool finger_crossing_a_wide_band_stays_one_touch()
{
	const Layout wide {48, 72, 22, 10};
	return check(drag_is_one_touch(wide, 40, 10, 40),
	             "a finger dragged across 10 stuck rows stays one touch in every frame");
}

// On the Surface Pro 5, two working rows separate the stuck rows 30 to 32 from row 35.
bool finger_crossing_surface_pro_5_rows_stays_one_touch()
{
	return check(drag_is_one_touch(SurfacePro5, Bridge, 18, 38),
	             "a finger dragged across the Surface Pro 5 stuck rows stays one touch");
}

// Drags the fingertip down to just above the stuck rows (its last row hidden), where it is still
// seen, and returns its index.
std::optional<usize> drag_to_stuck_rows(Finder<f64> &finder, const Layout &l)
{
	std::optional<usize> index {};
	for (Eigen::Index y0 = l.first - 12; y0 <= l.first - 3; y0++) {
		const auto contacts = find(finder, fingertip(l, 30, y0));
		if (contacts.size() == 1)
			index = contacts.front().index;
	}
	return index;
}

// A finger lifted next to the stuck rows is held, then released after the bridge frames.
bool finger_lifted_next_to_stuck_rows_is_released()
{
	auto finder = make_finder(Bridge);
	rest(finder, SurfaceBook2);
	drag_to_stuck_rows(finder, SurfaceBook2);

	usize held = 0;
	usize late = 0;
	for (usize i = 0; i < 2 * Bridge; i++) {
		const usize n = find(finder, resting(SurfaceBook2)).size();
		if (i < Bridge)
			held += n;
		else
			late += n;
	}

	spdlog::info("held for {} frames, {} contacts after", held, late);
	return check(held == Bridge && late == 0,
	             "a finger lifted next to stuck rows is released after the bridge frames");
}

// Lifts a finger next to the stuck rows, waits two frames, then touches with a fingertip whose
// top left cell is (x0, y0): returns whether the new touch continues the held finger.
bool new_touch_continues_held_finger(const Layout &l, const Eigen::Index x0,
                                     const Eigen::Index y0)
{
	auto finder = make_finder(Bridge);
	rest(finder, l);
	const auto held = drag_to_stuck_rows(finder, l);

	find(finder, resting(l));
	find(finder, resting(l));

	const auto contacts = find(finder, fingertip(l, x0, y0));

	bool same = false;
	for (const Contact<f64> &c : contacts) {
		const f64 row = c.mean.y() * casts::to<f64>(l.rows);
		if (row > casts::to<f64>(y0) - 1 && row < casts::to<f64>(y0) + 5)
			same |= c.index == held;
	}

	spdlog::info("{} contacts, the new touch has the held index: {}", contacts.size(), same);
	return same;
}

// A new touch far away while a finger is held must not continue that finger's stroke.
bool new_touch_far_from_held_finger_is_another_touch()
{
	return check(!new_touch_continues_held_finger(SurfaceBook2, 60, 5),
	             "a new touch far from a held finger is a separate touch");
}

// Next to a single stuck row, a touch 7 rows below is farther than any crossing of that row.
bool new_touch_beyond_a_narrow_band_is_another_touch()
{
	const Layout narrow {48, 72, 30, 1};
	return check(!new_touch_continues_held_finger(narrow, 30, 34),
	             "a new touch beyond a single stuck row is a separate touch");
}

// A finger lifted away from any stuck row is released at once, as before.
bool finger_lifted_away_from_stuck_rows_is_released_at_once()
{
	auto finder = make_finder(Bridge);
	rest(finder, SurfaceBook2);

	for (int i = 0; i < 10; i++)
		find(finder, fingertip(SurfaceBook2, 30, 8));

	const usize n = find(finder, resting(SurfaceBook2)).size();
	return check(n == 0, "a finger lifted away from stuck rows is released at once");
}

// Holds a shape at (30, y0) for 10 frames and lifts it: returns its centre row if it is still
// there after the lift.
template <usize H, usize W>
std::optional<f64> held_after_lift(const std::array<std::array<f64, W>, H> &shape,
                                   const Eigen::Index y0, const f64 scale)
{
	auto finder = make_finder(Bridge);
	rest(finder, SurfaceBook2);

	f64 centre = 0;
	for (int i = 0; i < 10; i++) {
		const auto contacts = find(finder, frame(SurfaceBook2, shape, 30, y0, scale));
		if (contacts.size() == 1)
			centre = contacts.front().mean.y() * casts::to<f64>(SurfaceBook2.rows);
	}

	if (find(finder, resting(SurfaceBook2)).empty())
		return std::nullopt;

	return centre;
}

// How far from the first stuck row the centre of a lifted shape can be and the shape still held.
template <usize H, usize W>
f64 farthest_held(const std::array<std::array<f64, W>, H> &shape, const f64 scale)
{
	f64 farthest = 0;
	for (Eigen::Index y0 = SurfaceBook2.first - casts::to_eigen(H) + 1; y0 > 5; y0--) {
		const auto centre = held_after_lift(shape, y0, scale);
		if (!centre.has_value())
			break;

		farthest = casts::to<f64>(SurfaceBook2.first) - centre.value();
	}
	return farthest;
}

// A thumb is bigger than a fingertip: its edge still lies on the stuck rows when its centre is
// farther from them, so it must be held from farther away.
bool held_distance_follows_the_finger_size()
{
	const f64 thumb = farthest_held(Thumb, 1.0);
	const f64 tip = farthest_held(Fingertip, 2.0);

	spdlog::info("held up to {:.1f} rows from the stuck rows: thumb, {:.1f}: fingertip", thumb, tip);
	return check(thumb > tip + 0.5,
	             "a bigger finger lifted farther from stuck rows is still held");
}

} // namespace

int main()
{
	try {
		bool ok = true;
		ok &= finger_crossing_stuck_rows_stays_one_touch();
		ok &= finger_crossing_a_wide_band_stays_one_touch();
		ok &= finger_crossing_surface_pro_5_rows_stays_one_touch();
		ok &= finger_lifted_next_to_stuck_rows_is_released();
		ok &= new_touch_far_from_held_finger_is_another_touch();
		ok &= new_touch_beyond_a_narrow_band_is_another_touch();
		ok &= finger_lifted_away_from_stuck_rows_is_released_at_once();
		ok &= held_distance_follows_the_finger_size();
		return ok ? EXIT_SUCCESS : EXIT_FAILURE;
	} catch (const std::exception &e) {
		spdlog::error("{}", e.what());
		return EXIT_FAILURE;
	}
}
