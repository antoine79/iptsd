// SPDX-License-Identifier: GPL-2.0-or-later

#ifndef IPTSD_CONTACTS_TRACKING_TRACKER_HPP
#define IPTSD_CONTACTS_TRACKING_TRACKER_HPP

#include "../contact.hpp"
#include "distances.hpp"

#include <common/casts.hpp>
#include <common/types.hpp>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <map>
#include <optional>
#include <vector>

namespace iptsd::contacts::tracking {

template <class T>
class Tracker {
public:
	static_assert(std::is_floating_point_v<T>);

private:
	// The last frame.
	std::vector<Contact<T>> m_last {};

	// The distances between all contacts from the current and the last frame.
	Image<T> m_distances {};

	// For how many frames a contact lost next to a row with stuck cells is kept.
	usize m_hold = 0;

	// A contact kept although it was lost: for how many frames, and how far from where it was
	// lost a contact may be to continue it.
	struct Held {
		usize age = 0;
		T reach = 0;
	};

	// The held contacts, by index.
	std::map<usize, Held> m_held {};

public:
	explicit Tracker(const usize hold = 0) : m_hold {hold} {};

	/*!
	 * Resets the tracker by clearing the stored copy of the last frame.
	 */
	void reset()
	{
		m_last.clear();
		m_held.clear();
	}

	/*!
	 * Runs the contact tracking algorithm over the contacts from the current frame.
	 *
	 * @param[in,out] frame The list of contacts that will be tracked.
	 * @param[in] clean_rows Per heatmap row, whether it has no cell at either end of the range.
	 * @param[in] cols The number of heatmap columns.
	 */
	void track(std::vector<Contact<T>> &frame,
	           const std::vector<bool> &clean_rows = {},
	           const Eigen::Index cols = 0)
	{
		usize counter = 0;

		// Assign unique indices to all contacts of the current frame.
		for (Contact<T> &contact : frame) {
			contact.index = this->find_new_index(counter);
			counter = contact.index.value() + 1;
		}

		if (!m_last.empty()) {
			const usize min = std::min(frame.size(), m_last.size());

			// Calculate the distances between all contacts from the current and last
			// frame
			distances::calculate(frame, m_last, m_distances);

			// A held contact may only be picked up by a contact that is close to it.
			for (Eigen::Index y = 0; y < m_distances.rows(); y++) {
				const auto held = m_held.find(m_last.at(casts::to_unsigned(y)).index.value());
				if (held == m_held.end())
					continue;

				const T reach = held->second.reach;
				m_distances.row(y) =
					(m_distances.row(y).array() > reach)
						.select(Eigen::NumTraits<T>::infinity(), m_distances.row(y));
			}

			// Copy the old indices back for the amount of contacts that can be tracked.
			for (usize i = 0; i < min; i++) {
				Eigen::Index y = 0;
				Eigen::Index x = 0;

				if (!std::isfinite(m_distances.minCoeff(&y, &x)))
					break;

				// Copy the index of the contact
				frame.at(casts::to_unsigned(x)).index =
					m_last.at(casts::to_unsigned(y)).index;

				// Invalidate all entries containing these contacts
				m_distances.row(y) = Eigen::NumTraits<T>::infinity();
				m_distances.col(x) = Eigen::NumTraits<T>::infinity();
			}

			this->hold(frame, clean_rows, cols);
			m_last.clear();
		}

		// Save a copy of the new data
		std::copy(frame.begin(), frame.end(), std::back_inserter(m_last));
	}

private:
	/*!
	 * Keeps the contacts of the last frame that are missing from this one, when they were lost
	 * next to a row with stuck cells, for up to m_hold frames at their last position.
	 *
	 * @param[in,out] frame The tracked contacts of this frame.
	 * @param[in] clean_rows Per heatmap row, whether it has no cell at either end of the range.
	 * @param[in] cols The number of heatmap columns.
	 */
	void hold(std::vector<Contact<T>> &frame,
	          const std::vector<bool> &clean_rows,
	          const Eigen::Index cols)
	{
		if (m_hold == 0 || clean_rows.empty())
			return;

		for (const Contact<T> &last : m_last) {
			const usize index = last.index.value();

			if (Contact<T>::find_in_frame(index, frame).has_value()) {
				m_held.erase(index);
				continue;
			}

			const auto it = m_held.find(index);

			if (it != m_held.end()) {
				if (it->second.age >= m_hold) {
					m_held.erase(it);
					continue;
				}

				it->second.age++;
				frame.push_back(last);
				continue;
			}

			const std::optional<T> reach = band_reach(last, clean_rows, cols);
			if (!reach.has_value())
				continue;

			m_held[index] = Held {1, reach.value()};
			frame.push_back(last);
		}
	}

	/*!
	 * If a row with stuck cells lies under the contact or within one row of its edge, measures
	 * the band of stuck rows there and returns how far from the contact a finger that crossed
	 * the band can reappear: the band's height plus the contact's size plus two rows.
	 *
	 * The contact's size is its diameter at one standard deviation on each side, so half of it
	 * reaches about its edge. Working rows between stuck ones belong to the band while they are
	 * fewer than twice that size, the whole finger: it cannot be seen between them.
	 *
	 * @param[in] contact The contact that was lost.
	 * @param[in] clean_rows Per heatmap row, whether it has no cell at either end of the range.
	 * @param[in] cols The number of heatmap columns.
	 * @return The reach, in the units of the contact's position, or nothing if no stuck row
	 *         is next to the contact.
	 */
	[[nodiscard]] static std::optional<T> band_reach(const Contact<T> &contact,
	                                                 const std::vector<bool> &clean_rows,
	                                                 const Eigen::Index cols)
	{
		const Eigen::Index n = casts::to_eigen(clean_rows.size());
		const T rows = casts::to<T>(n);
		const T diagonal = std::hypot(rows, casts::to<T>(cols));

		const T y = contact.normalized ? contact.mean.y() * rows : contact.mean.y();
		const T size = contact.size.maxCoeff() * (contact.normalized ? diagonal : 1);

		const auto stuck = [&](const Eigen::Index r) {
			return !clean_rows.at(casts::to_unsigned(r));
		};

		// Row r covers [r, r + 1).
		const T half = (size / 2) + 1;
		const Eigen::Index lo = std::max<Eigen::Index>(casts::to_eigen(std::floor(y - half)), 0);
		const Eigen::Index hi =
			std::min<Eigen::Index>(casts::to_eigen(std::floor(y + half)), n - 1);

		std::optional<Eigen::Index> nearest {};
		for (Eigen::Index r = lo; r <= hi; r++) {
			if (!stuck(r))
				continue;

			const T d = std::abs(casts::to<T>(r) + casts::to<T>(0.5) - y);
			if (!nearest.has_value() ||
			    d < std::abs(casts::to<T>(nearest.value()) + casts::to<T>(0.5) - y))
				nearest = r;
		}

		if (!nearest.has_value())
			return std::nullopt;

		const T gap = 2 * size;

		Eigen::Index first = nearest.value();
		for (Eigen::Index r = first - 1, run = 0; r >= 0; r--) {
			if (stuck(r)) {
				first = r;
				run = 0;
			} else if (casts::to<T>(++run) >= gap) {
				break;
			}
		}

		Eigen::Index last = nearest.value();
		for (Eigen::Index r = last + 1, run = 0; r < n; r++) {
			if (stuck(r)) {
				last = r;
				run = 0;
			} else if (casts::to<T>(++run) >= gap) {
				break;
			}
		}

		const T reach = casts::to<T>(last - first + 1) + size + 2;
		return contact.normalized ? reach / rows : reach;
	}

	/*!
	 * Searches for an index that is not already used by a contact from the last frame.
	 *
	 * @param[in] min The new index has to be at least this value.
	 * @return A new unique index that was not used before.
	 */
	[[nodiscard]] usize find_new_index(usize min) const
	{
		while (true) {
			if (!Contact<T>::find_in_frame(min, m_last).has_value())
				return min;

			min++;
		}
	}
};

} // namespace iptsd::contacts::tracking

#endif // IPTSD_CONTACTS_TRACKING_TRACKER_HPP
