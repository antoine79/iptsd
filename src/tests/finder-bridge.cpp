// SPDX-License-Identifier: GPL-2.0-or-later

// Tests for bridging a finger across rows stuck at the end of the range, with heatmaps shaped
// like the Surface Book 2 13" (IPTS EDS1) touchscreen, whose rows 30 to 33 read raw 0 at the end
// of December 2026.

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

constexpr Eigen::Index Rows = 48;
constexpr Eigen::Index Cols = 72;

constexpr f64 Rest = 74.0 / 255.0;
constexpr f64 Max = 1.0;

constexpr Eigen::Index StuckFirst = 30;
constexpr Eigen::Index StuckCount = 4;

constexpr usize Bridge = 16;

// A light fingertip recorded on 18 Dec 2026 (frame 7985 of the touch test), rise over rest.
constexpr std::array<std::array<f64, 5>, 4> Fingertip {{
	{4, 13, 13, 5, 1},
	{2, 67, 85, 11, 0},
	{4, 36, 55, 5, 0},
	{1, 5, 4, 0, 0},
}};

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

bool stuck(const Eigen::Index y)
{
	return y >= StuckFirst && y < StuckFirst + StuckCount;
}

// The resting heatmap with the stuck rows, and a fingertip (twice the recorded one) whose top
// row is y0, unless y0 is negative. Stuck rows stay at the end of the range under the finger.
Image<f64> frame(const Eigen::Index x0 = 0, const Eigen::Index y0 = -1)
{
	Image<f64> img = Image<f64>::Constant(Rows, Cols, Rest);
	img.middleRows(StuckFirst, StuckCount).setConstant(Max);

	if (y0 < 0)
		return img;

	for (usize y = 0; y < Fingertip.size(); y++) {
		const Eigen::Index row = y0 + casts::to_eigen(y);
		if (stuck(row))
			continue;

		for (usize x = 0; x < Fingertip.at(y).size(); x++)
			img(row, x0 + casts::to_eigen(x)) += 2.0 * Fingertip.at(y).at(x) / 255.0;
	}

	return img;
}

std::vector<Contact<f64>> find(Finder<f64> &finder, const Image<f64> &img)
{
	std::vector<Contact<f64>> contacts {};
	finder.find(img, contacts);
	return contacts;
}

void rest(Finder<f64> &finder)
{
	for (int i = 0; i < 100; i++)
		find(finder, frame());
}

// Drags the fingertip at column 30 from row 18 down to row 40, one row every two frames, and
// returns the index of the first contact seen.
std::optional<usize> drag_down(Finder<f64> &finder, usize &missed, usize &switched)
{
	std::optional<usize> first {};

	for (Eigen::Index y0 = 18; y0 <= 40; y0++) {
		for (int i = 0; i < 2; i++) {
			const auto contacts = find(finder, frame(30, y0));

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

	return first;
}

// The finger is lost for a few frames while it crosses the stuck rows: it must stay one touch.
bool finger_crossing_stuck_rows_stays_one_touch()
{
	auto finder = make_finder(Bridge);
	rest(finder);

	usize missed = 0;
	usize switched = 0;
	drag_down(finder, missed, switched);

	spdlog::info("{} frames without the finger, {} frames with another index", missed, switched);
	return check(missed == 0 && switched == 0,
	             "a finger dragged across stuck rows stays one touch in every frame");
}

// Drags the fingertip down to just above the stuck rows (top row 27, its last row hidden), where
// it is still seen.
std::optional<usize> drag_to_stuck_rows(Finder<f64> &finder)
{
	std::optional<usize> index {};
	for (Eigen::Index y0 = 18; y0 <= 27; y0++) {
		const auto contacts = find(finder, frame(30, y0));
		if (contacts.size() == 1)
			index = contacts.front().index;
	}
	return index;
}

// A finger lifted next to the stuck rows is held, then released after the bridge frames.
bool finger_lifted_next_to_stuck_rows_is_released()
{
	auto finder = make_finder(Bridge);
	rest(finder);
	drag_to_stuck_rows(finder);

	usize held = 0;
	usize late = 0;
	for (usize i = 0; i < 2 * Bridge; i++) {
		const usize n = find(finder, frame()).size();
		if (i < Bridge)
			held += n;
		else
			late += n;
	}

	spdlog::info("held for {} frames, {} contacts after", held, late);
	return check(held == Bridge && late == 0,
	             "a finger lifted next to stuck rows is released after the bridge frames");
}

// A new touch far away while a finger is held must not continue that finger's stroke.
bool new_touch_far_from_held_finger_is_another_touch()
{
	auto finder = make_finder(Bridge);
	rest(finder);
	const auto held = drag_to_stuck_rows(finder);

	find(finder, frame());
	find(finder, frame());

	const auto contacts = find(finder, frame(60, 5));

	usize far = 0;
	bool same = false;
	for (const Contact<f64> &c : contacts) {
		if (c.mean.y() < 0.3) {
			far++;
			same |= c.index == held;
		}
	}

	spdlog::info("{} contacts, {} far away, far one has the held index: {}", contacts.size(),
	             far, same);
	return check(contacts.size() == 2 && far == 1 && !same,
	             "a new touch far from a held finger is a separate touch");
}

// A finger lifted away from any stuck row is released at once, as before.
bool finger_lifted_away_from_stuck_rows_is_released_at_once()
{
	auto finder = make_finder(Bridge);
	rest(finder);

	for (int i = 0; i < 10; i++)
		find(finder, frame(30, 8));

	const usize n = find(finder, frame()).size();
	return check(n == 0, "a finger lifted away from stuck rows is released at once");
}

} // namespace

int main()
{
	try {
		bool ok = true;
		ok &= finger_crossing_stuck_rows_stays_one_touch();
		ok &= finger_lifted_next_to_stuck_rows_is_released();
		ok &= new_touch_far_from_held_finger_is_another_touch();
		ok &= finger_lifted_away_from_stuck_rows_is_released_at_once();
		return ok ? EXIT_SUCCESS : EXIT_FAILURE;
	} catch (const std::exception &e) {
		spdlog::error("{}", e.what());
		return EXIT_FAILURE;
	}
}
