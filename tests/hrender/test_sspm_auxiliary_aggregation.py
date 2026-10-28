"""CPU membership invariants for auxiliary cell sharing; no renderer/GPU use.

The reference sums a Boolean event-to-terminal relation directly. Sharing is
allowed only for an event accepted by every group member; all other accepted
members retain private contributions. Counts and integer RGB weights make any
missing/duplicated event observable without floating-point tolerance.
"""
import math
import struct
import unittest


def zero_outputs(patch_count):
    return [[[0, 0, 0, 0] for _ in range(2)] for _ in range(patch_count)]


def add_event(output, event):
    _, color, kind = event
    output[kind][0] += 1
    for channel, value in enumerate(color, 1):
        output[kind][channel] += value


def original(cells, patch_count):
    output = zero_outputs(patch_count)
    for members, events in cells:
        for event in events:
            for patch in members:
                if event[0] & (1 << patch):
                    add_event(output[patch], event)
    return output


def shared(cells, keys, bin_capacity):
    private = zero_outputs(len(keys))
    cell_bins = []
    reservations = physical = logical = 0
    for members, events in cells:
        groups = {}
        for patch in members:
            groups.setdefault(keys[patch], []).append(patch)
        fallback = False
        for _ in groups:
            reserved = reservations
            reservations += 1
            if reserved >= bin_capacity:
                fallback = True
                break
        bins = {} if fallback else {key: zero_outputs(1)[0] for key in groups}
        cell_bins.append(bins)
        for event in events:
            if fallback:
                for patch in members:
                    if event[0] & (1 << patch):
                        add_event(private[patch], event)
                        physical += 1
                        logical += 1
                continue
            for key, group in groups.items():
                accepted = [patch for patch in group if event[0] & (1 << patch)]
                physical += 1 if len(accepted) == len(group) else len(accepted)
                logical += len(accepted)
                if len(accepted) == len(group):
                    add_event(bins[key], event)
                else:
                    for patch in accepted:
                        add_event(private[patch], event)
    # Resolve independently visits each original support cell, then adds its
    # shared group bin to the already accumulated private exception events.
    output = private
    for (members, _), bins in zip(cells, cell_bins):
        for patch in members:
            contribution = bins.get(keys[patch])
            if contribution is not None:
                for kind in range(2):
                    for component in range(4):
                        output[patch][kind][component] += contribution[kind][component]
    return output, physical, logical


def events_for(members):
    events = []
    for local in range(1 << len(members)):
        mask = sum(1 << patch for index, patch in enumerate(members) if local & (1 << index))
        for kind in range(2):
            events.append((mask, (local + 1, 3 * local + kind + 2, 7 * local + 5), kind))
    return events


class AuxiliaryAggregationTests(unittest.TestCase):
    def test_every_acceptance_subset_both_photon_classes(self):
        for size in range(1, 6):
            members = list(range(size))
            cells = [(members, events_for(members))]
            keys = [(1, 2, 3, (0, 0, 1065353216))] * size
            expected = original(cells, size)
            for capacity in (0, 1, 2):
                actual, physical, logical = shared(cells, keys, capacity)
                self.assertEqual(actual, expected)
                self.assertEqual(logical, sum(channel[0] for patch in expected for channel in patch))
                self.assertLessEqual(physical, logical)

    def test_multiple_cells_exact_normal_keys_and_partial_overflow(self):
        # +0 and -0 bits stay distinct keys, even though dot products may accept
        # both. A patch contributes once to each cell in its original support.
        keys = [(1, 2, 3, (0, 0, 1065353216)), (1, 2, 3, (0, 0, 1065353216)),
                (1, 2, 3, (2147483648, 0, 1065353216)), (4, 2, 3, (0, 0, 1065353216))]
        for order in ((0, 1, 2, 3), (3, 2, 1, 0)):
            supports = [[patch for patch in order if patch in allowed] for allowed in ((0, 1, 2), (1, 2, 3))]
            cells = [(members, events_for(members)) for members in supports]
            for reverse in (False, True):
                ordered = list(reversed(cells)) if reverse else cells
                expected = original(ordered, len(keys))
                for capacity in range(7):
                    actual, physical, logical = shared(ordered, keys, capacity)
                    self.assertEqual(actual, expected)
                    self.assertLessEqual(physical, logical)

    def test_same_primitive_does_not_replace_individual_plane_limits(self):
        areas = (4e-12, 4e-8)
        distance = 1e-5
        accepted = [distance <= max(1e-6, .25 * math.sqrt(area)) for area in areas]
        self.assertEqual(accepted, [False, True])
        cells = [([0, 1], [(2, (2, 3, 7), 0)])]
        keys = [(1, 2, 3, (0, 0, 1065353216))] * 2
        self.assertEqual(shared(cells, keys, 1)[0], original(cells, 2))

    def test_uint_count_sum_precedes_one_float_conversion(self):
        f32 = lambda value: struct.unpack('<f', struct.pack('<f', value))[0]
        counts = (1 << 24, 1, 1)
        integer_first = f32(sum(counts))
        repeated_float = f32(f32(f32(counts[0]) + counts[1]) + counts[2])
        self.assertEqual(integer_first, (1 << 24) + 2)
        self.assertNotEqual(integer_first, repeated_float)


if __name__ == '__main__':
    unittest.main()
