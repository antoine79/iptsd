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

	// The contacts that are kept although they were lost, by index: for how many frames.
	std::map<usize, usize> m_held {};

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
	 */
	void track(std::vector<Contact<T>> &frame, const std::vector<bool> &clean_rows = {})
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
			const T reach = this->reach(clean_rows.size());
			for (Eigen::Index y = 0; y < m_distances.rows(); y++) {
				if (m_held.count(m_last.at(casts::to_unsigned(y)).index.value()) == 0)
					continue;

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

			this->hold(frame, clean_rows);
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
	 */
	void hold(std::vector<Contact<T>> &frame, const std::vector<bool> &clean_rows)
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
			const usize age = it == m_held.end() ? 0 : it->second;

			if (age >= m_hold || (age == 0 && !next_to_stuck_row(last, clean_rows))) {
				m_held.erase(index);
				continue;
			}

			frame.push_back(last);
			m_held[index] = age + 1;
		}
	}

	/*!
	 * Whether a row with stuck cells is within two rows of the contact.
	 */
	[[nodiscard]] static bool next_to_stuck_row(const Contact<T> &contact,
	                                            const std::vector<bool> &clean_rows)
	{
		const T rows = casts::to<T>(clean_rows.size());
		const T y = contact.normalized ? contact.mean.y() * rows : contact.mean.y();

		const Eigen::Index center = casts::to_eigen(std::floor(y));
		const Eigen::Index first = std::max<Eigen::Index>(center - 2, 0);
		const Eigen::Index last =
			std::min<Eigen::Index>(center + 2, casts::to_eigen(clean_rows.size()) - 1);

		for (Eigen::Index r = first; r <= last; r++) {
			if (!clean_rows.at(casts::to_unsigned(r)))
				return true;
		}

		return false;
	}

	/*!
	 * How far a held contact may be from where it was lost to be picked up again: 10 rows.
	 * shortcut: a fixed reach covers bands of up to about 6 stuck rows; tie it to the band's
	 * height if wider bands show up.
	 */
	[[nodiscard]] static T reach(const usize rows)
	{
		if (rows == 0)
			return Eigen::NumTraits<T>::infinity();

		return casts::to<T>(10) / casts::to<T>(rows);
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
