"""The scoring of tools/evaluate_chords.py, on cases worked out by hand. Run: python3 tests/evaluate_chords_test.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / 'tools'))
import evaluate_chords as e  # noqa: E402

C, G, AM = (0, 'maj'), (7, 'maj'), (9, 'min')


class Scoring(unittest.TestCase):
    def test_names(self):
        self.assertEqual(e.reference_chord('F#:7'), (6, 'maj'))
        self.assertEqual(e.reference_chord('Bb:min'), (10, 'min'))
        self.assertEqual(e.reference_chord('A#:hdim7'), (10, None))
        self.assertEqual(e.shown_chord('C#7'), (1, 'maj'))
        self.assertEqual(e.shown_chord('A#m'), (10, 'min'))

    def test_late_chord_counts_as_wrong(self):
        r = e.score([(0, 2, C), (2, 4, G)], [(0.5, C), (2.5, G)])
        self.assertEqual((r['right'], r['judged'], r['delays']), (3.0, 4, [0.5, 0.5]))
        self.assertEqual((r['changes'], r['real']), (1, 1))

    def test_relative_minor_is_wrong(self):
        r = e.score([(0, 2, C)], [(0, AM)])
        self.assertEqual((r['right'], r['root'], r['delays']), (0, 0, []))

    def test_half_diminished_counts_for_the_root_only(self):
        r = e.score([(0, 2, (0, None)), (2, 4, G)], [(0, C), (2, G)])
        self.assertEqual((r['right'], r['judged'], r['root'], r['total'], r['chords']), (2, 2, 4, 4, 1))

    def test_another_shape_of_the_chord_is_not_a_change(self):
        self.assertEqual(e.score([(0, 4, C)], [(0, C), (1, C), (2, G)])['changes'], 1)

    def test_what_follows_the_last_chord_is_ignored(self):
        r = e.score([(0, 2, C)], [(0, C), (3, G)])
        self.assertEqual((r['right'], r['changes']), (2, 0))

    def test_nothing_shown(self):
        r = e.score([(0, 2, C)], [])
        self.assertEqual((r['right'], r['changes'], r['chords']), (0, 0, 1))


if __name__ == '__main__':
    unittest.main()
