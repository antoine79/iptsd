// SPDX-License-Identifier: GPL-2.0-or-later

// Tests for the adaptive neutral mode of the contact detector, with heatmaps shaped like the
// Surface Book 2 13" (IPTS EDS1) touchscreen at rest.

#include <common/types.hpp>
#include <contacts/contact.hpp>
#include <contacts/detection/config.hpp>
#include <contacts/detection/detector.hpp>

#include <spdlog/spdlog.h>

#include <array>
#include <cstdlib>
#include <exception>
#include <vector>

namespace {

using namespace iptsd;
using namespace iptsd::contacts;

constexpr Eigen::Index Rows = 48;
constexpr Eigen::Index Cols = 72;

constexpr f64 Rest = 74.0 / 255.0;
constexpr f64 Max = 1.0;

// The cells of row 31 that read 255 at rest on the Surface Book 2, next to rows 30 and 32
// that read 255 in all but their last cell (recorded with iptsd-dump, 28 Nov 2026).
constexpr std::array<Eigen::Index, 31> HighCells {
	1,  3,  9,  12, 13, 17, 21, 24, 29, 31, 34, 36, 37, 38, 42, 45,
	46, 48, 52, 53, 55, 56, 57, 58, 60, 62, 63, 65, 66, 69, 70,
};

bool check(const bool ok, const char *what)
{
	if (ok)
		spdlog::info("PASS: {}", what);
	else
		spdlog::error("FAIL: {}", what);

	return ok;
}

detection::Detector<f64> make_detector(const f64 keep = 0)
{
	detection::Config<f64> config {};
	config.keep_threshold = keep / 255.0;
	config.normalize = true;
	config.neutral_value_algorithm = detection::neutral::Algorithm::ADAPTIVE;
	config.activation_threshold = 40.0 / 255.0;
	config.deactivation_threshold = 36.0 / 255.0;
	config.neutral_value_backoff = 16;
	return detection::Detector<f64> {config};
}

// The resting heatmap: rows 30 and 32 at 255 but for their last cell, row 31 with HighCells at
// 255, the rest at 74.
Image<f64> resting()
{
	Image<f64> img = Image<f64>::Constant(Rows, Cols, Rest);
	img.row(30).head(Cols - 1).setConstant(Max);
	img.row(32).head(Cols - 1).setConstant(Max);

	for (const Eigen::Index x : HighCells)
		img(31, x) = Max;

	return img;
}

usize count(detection::Detector<f64> &detector, const Image<f64> &img)
{
	std::vector<Contact<f64>> contacts {};
	detector.detect(img, contacts);
	return contacts.size();
}

// For under a second, all HighCells drop to the resting level together, then return to 255.
// The recording had four such dips in an hour, each 9 frames long.
bool row_31_dips_do_not_leave_a_contact()
{
	auto detector = make_detector();
	const Image<f64> rest = resting();

	Image<f64> dip = rest;
	for (const Eigen::Index x : HighCells)
		dip(31, x) = Rest;

	usize before = 0;
	for (int i = 0; i < 100; i++)
		before += count(detector, rest);

	bool ok = check(before == 0, "the resting heatmap has no contact");

	for (int d = 0; d < 4; d++) {
		for (int i = 0; i < 9; i++)
			count(detector, dip);

		usize after = 0;
		for (int i = 0; i < 100; i++)
			after += count(detector, rest);

		spdlog::info("dip {}: {} contacts in the 100 resting frames after it",
		             d + 1,
		             after);
		ok &= check(after == 0, "a short dip of the cells at 255 leaves no contact behind");
	}

	return ok;
}

// A fingertip: a 3 by 3 blob well above the resting level, away from the rows at 255.
Image<f64> with_finger(Image<f64> img)
{
	for (Eigen::Index y = 10; y <= 12; y++) {
		for (Eigen::Index x = 20; x <= 22; x++)
			img(y, x) = 160.0 / 255.0;
	}

	img(11, 21) = 200.0 / 255.0;
	return img;
}

// A finger that rests on the screen for a long time is still a contact.
bool finger_held_still_stays_a_contact()
{
	auto detector = make_detector();
	const Image<f64> rest = resting();
	const Image<f64> touch = with_finger(rest);

	for (int i = 0; i < 100; i++)
		count(detector, rest);

	usize missed = 0;
	for (int i = 0; i < 2000; i++)
		missed += count(detector, touch) == 1 ? 0 : 1;

	return check(missed == 0, "a finger held still for 2000 frames is detected in every frame");
}

// The cells of row 42 that read 255 on 18 Dec 2026 while rows 41 and 43 read about 74 in every
// cell (recorded with ipts-record, 01:30 to 01:56). Which cells stick changes every few minutes.
constexpr std::array<Eigen::Index, 30> StuckCells {
	5,  7,  16, 17, 19, 21, 22, 24, 26, 28, 29, 32, 33, 38, 40,
	44, 46, 47, 48, 50, 51, 52, 56, 58, 60, 61, 62, 63, 65, 70,
};

usize contacts_after_rest(const Image<f64> &changed)
{
	auto detector = make_detector();
	const Image<f64> rest = Image<f64>::Constant(Rows, Cols, Rest);

	for (int i = 0; i < 100; i++)
		count(detector, rest);

	usize contacts = 0;
	for (int i = 0; i < 100; i++)
		contacts += count(detector, changed);

	return contacts;
}

// Cells of one row that stick at 255 after the resting heatmap was learned: no finger raises
// one row without the rows above and below it.
bool cells_stuck_in_one_row_are_not_contacts()
{
	Image<f64> stuck = Image<f64>::Constant(Rows, Cols, Rest);
	for (const Eigen::Index x : StuckCells)
		stuck(42, x) = Max;

	const usize n = contacts_after_rest(stuck);
	spdlog::info("{} contacts in 100 frames with stuck cells in row 42", n);
	return check(n == 0, "cells stuck at 255 in one row are not contacts");
}

// Rows 41 and 42 at the first phantom contact of 18 Dec 08:19 (replay of the ipts-record session):
// the resting pattern iptsd had learned for each row, and what the rows read. Row 41 rose by about
// 42 across its width while the cells of row 42 below 255 jumped to 255.
constexpr std::array<f64, Cols> Row41Rest {
	105, 106, 105, 102, 102, 102, 102, 102, 105, 107, 106, 104, 104, 104, 105, 102, 106, 107,
	106, 104, 104, 104, 109, 103, 107, 107, 107, 107, 109, 107, 105, 106, 108, 108, 108, 109,
	108, 107, 108, 107, 109, 109, 107, 108, 108, 109, 108, 109, 110, 109, 109, 109, 109, 108,
	108, 109, 109, 110, 110, 110, 110, 108, 109, 109, 110, 109, 109, 109, 108, 109, 109, 87,
};

constexpr std::array<f64, Cols> Row41Fault {
	145, 148, 147, 145, 147, 145, 144, 143, 145, 148, 148, 145, 145, 147, 147, 144, 149, 149,
	148, 145, 147, 145, 148, 144, 147, 147, 147, 148, 149, 147, 148, 145, 150, 149, 150, 148,
	148, 148, 148, 147, 150, 150, 150, 150, 150, 149, 149, 149, 151, 151, 151, 150, 150, 149,
	149, 148, 152, 151, 152, 152, 151, 152, 149, 150, 151, 153, 150, 150, 150, 150, 151, 102,
};

constexpr std::array<f64, Cols> Row42Rest {
	218, 247, 248, 196, 242, 244, 249, 221, 255, 222, 247, 206, 242, 211, 255, 251, 250, 255,
	255, 252, 255, 115, 170, 192, 255, 155, 255, 255, 255, 255, 255, 255, 255, 255, 255, 247,
	255, 255, 255, 255, 255, 96, 255, 191, 255, 255, 246, 255, 255, 135, 255, 255, 140, 195,
	255, 255, 255, 255, 161, 255, 86, 255, 255, 255, 255, 255, 255, 134, 255, 204, 255, 1,
};

// The fault spread to two rows, each raising the other's neighbours. Row 41's 4 resting
// patterns were already taken by earlier dips, so its rise is not learned as a new one.
bool stuck_cells_next_to_a_raised_row_are_not_contacts()
{
	auto detector = make_detector();
	Image<f64> rest = Image<f64>::Constant(Rows, Cols, Rest);
	for (Eigen::Index x = 0; x < Cols; x++) {
		rest(41, x) = Row41Rest.at(casts::to<usize>(x)) / 255.0;
		rest(42, x) = Row42Rest.at(casts::to<usize>(x)) / 255.0;
	}

	for (int i = 0; i < 100; i++)
		count(detector, rest);

	for (const f64 dip : {20.0, 40.0, 60.0}) {
		Image<f64> low = rest;
		low.row(41).array() -= dip / 255.0;
		for (int i = 0; i < 20; i++)
			count(detector, low);
	}

	Image<f64> fault = rest;
	for (Eigen::Index x = 0; x < Cols; x++)
		fault(41, x) = Row41Fault.at(casts::to<usize>(x)) / 255.0;
	fault(42, Eigen::placeholders::all).setConstant(Max);

	usize n = 0;
	for (int i = 0; i < 100; i++)
		n += count(detector, fault);

	spdlog::info("{} contacts in 100 frames with row 41 raised and row 42 stuck", n);
	return check(n == 0, "stuck cells next to a raised row are not contacts");
}

// A light fingertip centred between two rows: the second row reads half the first.
bool finger_on_two_rows_is_a_contact()
{
	Image<f64> touch = Image<f64>::Constant(Rows, Cols, Rest);
	for (Eigen::Index x = 30; x <= 32; x++) {
		touch(20, x) = Rest + (120.0 / 255.0);
		touch(21, x) = Rest + (60.0 / 255.0);
	}

	const usize n = contacts_after_rest(touch);
	return check(n == 100, "a finger covering two rows is detected in every frame");
}

// A light fingertip recorded on 18 Dec 2026 (frame 7985 of the touch test): its rise over the
// resting value, rows 8 to 11 around column 33. Blurred, its peak reads about 47.
constexpr std::array<std::array<f64, 5>, 4> Fingertip {{
	{4, 13, 13, 5, 1},
	{2, 67, 85, 11, 0},
	{4, 36, 55, 5, 0},
	{1, 5, 4, 0, 0},
}};

Image<f64> with_fingertip(const Eigen::Index x0, const Eigen::Index y0, const f64 scale)
{
	Image<f64> img = Image<f64>::Constant(Rows, Cols, Rest);
	for (usize y = 0; y < Fingertip.size(); y++) {
		for (usize x = 0; x < Fingertip.at(y).size(); x++) {
			img(y0 + casts::to_eigen(y), x0 + casts::to_eigen(x)) +=
				scale * Fingertip.at(y).at(x) / 255.0;
		}
	}
	return img;
}

// Detects the light fingertip at (30, 10) for 20 frames, then shows what follows for 30 frames
// and returns the number of contacts in those 30 frames.
usize contacts_after_fingertip(const Image<f64> &next)
{
	auto detector = make_detector(24);
	const Image<f64> rest = Image<f64>::Constant(Rows, Cols, Rest);

	for (int i = 0; i < 100; i++)
		count(detector, rest);

	for (int i = 0; i < 20; i++)
		count(detector, with_fingertip(30, 10, 1.0));

	usize n = 0;
	for (int i = 0; i < 30; i++)
		n += count(detector, next);

	return n;
}

// While dragging, the fingertip's blurred peak dips to 31-39 for about 0.2 s: it must not be
// lifted and come back as a new touch.
bool finger_fading_below_activation_stays_a_contact()
{
	const usize n = contacts_after_fingertip(with_fingertip(30, 10, 0.7));
	spdlog::info("{} contacts in 30 frames after the fingertip faded to 70 %", n);
	return check(n == 30, "a finger fading below the activation threshold stays a contact");
}

// Only a finger that was already there is kept: a new one needs the activation threshold.
bool weak_new_finger_is_not_a_contact()
{
	auto detector = make_detector(24);
	const Image<f64> rest = Image<f64>::Constant(Rows, Cols, Rest);

	for (int i = 0; i < 100; i++)
		count(detector, rest);

	usize n = 0;
	for (int i = 0; i < 30; i++)
		n += count(detector, with_fingertip(30, 10, 0.7));

	return check(n == 0, "a new finger below the activation threshold is not a contact");
}

// A weak peak far from where the finger was is not kept either.
bool weak_finger_far_away_is_not_a_contact()
{
	const usize n = contacts_after_fingertip(with_fingertip(50, 25, 0.7));
	return check(n == 0, "a weak finger far from the last one is not a contact");
}

// Rows 30 to 32 rest at raw 0 (the end of the range, 1.0 here) in every recording since 29 Nov
// 2026 and cannot sense a finger. A light tap of 19 Dec 00:22 (frame 22669 of the retest),
// centred on row 29 next to them: its rise on rows 28 and 29, columns 30 to 33.
constexpr std::array<std::array<f64, 4>, 2> TapAbovePinned {{
	{3, 13, 10, 3},
	{15, 98, 79, 7},
}};

bool tap_next_to_pinned_rows_is_a_contact()
{
	auto detector = make_detector();

	Image<f64> rest = Image<f64>::Constant(Rows, Cols, Rest);
	rest.middleRows(30, 3).setConstant(Max);

	Image<f64> tap = rest;
	for (usize y = 0; y < TapAbovePinned.size(); y++) {
		for (usize x = 0; x < TapAbovePinned.at(y).size(); x++) {
			tap(28 + casts::to_eigen(y), 30 + casts::to_eigen(x)) +=
				TapAbovePinned.at(y).at(x) / 255.0;
		}
	}

	for (int i = 0; i < 100; i++)
		count(detector, rest);

	usize n = 0;
	for (int i = 0; i < 6; i++)
		n += count(detector, tap);

	spdlog::info("{} contacts in 6 frames of a tap next to pinned rows", n);
	return check(n == 6, "a tap next to rows pinned at the end of the range is a contact");
}

// Raw values of row 41 in the touch test of 18 Dec 2026: at rest (frame 6500), and as it flipped
// (frame 24306), while row 42 went to 0 and row 38, which rested at 0, came back to 180.
constexpr std::array<f64, Cols> Row41RawRest {
	180, 180, 180, 181, 138, 208, 152, 180, 102, 0, 185, 183, 0, 0, 182, 180, 180, 180,
	180, 183, 133, 181, 165, 181, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180,
	180, 180, 180, 180, 180, 180, 180, 180, 182, 142, 157, 133, 181, 117, 175, 182, 91, 121,
	242, 182, 182, 180, 180, 180, 180, 181, 135, 184, 171, 185, 180, 185, 79, 221, 188, 183,
};

constexpr std::array<f64, Cols> Row41RawFlip {
	0, 0, 68, 105, 0, 254, 0, 197, 59, 7, 254, 0, 39, 0, 0, 7, 86, 85,
	0, 197, 82, 196, 254, 169, 224, 34, 97, 254, 163, 242, 0, 185, 138, 159, 145, 112,
	241, 254, 254, 233, 0, 174, 0, 56, 151, 199, 254, 47, 254, 226, 254, 254, 86, 0,
	194, 185, 253, 231, 101, 117, 0, 235, 254, 42, 241, 254, 76, 254, 127, 0, 195, 202,
};

// Cells that drop to 0 while their row normally rests at 180 are stuck, not pinned: they must not
// be rebuilt from neighbours that are themselves half stuck.
bool rows_flipping_to_zero_are_not_contacts()
{
	auto detector = make_detector();

	Image<f64> rest = Image<f64>::Constant(Rows, Cols, Rest);
	rest.row(38).setConstant(Max);
	rest(38, Cols - 1) = 1.0 - (95.0 / 255.0);

	Image<f64> flip = Image<f64>::Constant(Rows, Cols, Rest);
	flip.row(42).setConstant(Max);

	for (Eigen::Index x = 0; x < Cols; x++) {
		rest(41, x) = 1.0 - (Row41RawRest.at(casts::to<usize>(x)) / 255.0);
		flip(41, x) = 1.0 - (Row41RawFlip.at(casts::to<usize>(x)) / 255.0);
	}

	for (int i = 0; i < 100; i++)
		count(detector, rest);

	// Rows 41 and 42 had flipped many times before: their 4 resting patterns are taken, one of
	// them with both rows at the end of the range.
	Image<f64> pinned = rest;
	pinned.middleRows(41, 2).setConstant(Max);
	for (int i = 0; i < 20; i++)
		count(detector, pinned);

	for (const f64 dip : {20.0, 40.0}) {
		Image<f64> low = rest;
		low.middleRows(41, 2).array() -= dip / 255.0;
		for (int i = 0; i < 20; i++)
			count(detector, low);
	}

	usize n = 0;
	for (int i = 0; i < 6; i++)
		n += count(detector, flip);

	spdlog::info("{} contacts in 6 frames with rows 41 and 42 flipping to 0", n);
	return check(n == 0, "rows flipping to the end of the range are not contacts");
}

} // namespace

int main()
{
	spdlog::set_pattern("[%X.%e] [%^%l%$] %v");

	try {
		bool ok = row_31_dips_do_not_leave_a_contact();
		ok &= finger_held_still_stays_a_contact();
		ok &= cells_stuck_in_one_row_are_not_contacts();
		ok &= stuck_cells_next_to_a_raised_row_are_not_contacts();
		ok &= finger_on_two_rows_is_a_contact();
		ok &= finger_fading_below_activation_stays_a_contact();
		ok &= weak_new_finger_is_not_a_contact();
		ok &= weak_finger_far_away_is_not_a_contact();
		ok &= tap_next_to_pinned_rows_is_a_contact();
		ok &= rows_flipping_to_zero_are_not_contacts();
		return ok ? EXIT_SUCCESS : EXIT_FAILURE;
	} catch (const std::exception &e) {
		spdlog::error(e.what());
		return EXIT_FAILURE;
	}
}
