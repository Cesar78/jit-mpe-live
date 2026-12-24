"""The note generation of tools/make_mixes.py (no SoundFont or numpy needed). Run: python3 tests/make_mixes_test.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / 'tools'))
import make_mixes as m  # noqa: E402

# Two bars of 4/4 at 120 BPM: C for a bar, then A minor; key of C major
BEATS = [(0.5 * i, i % 4 + 1) for i in range(9)]  # one beat after the last, as read_song adds
CHORDS = [(0.0, 2.0, (0, 'maj')), (2.0, 4.0, (9, 'min'))]
KEY = (0, m.MAJOR)


def classes(notes):
    return {midi % 12 for _, _, midi, _ in notes}


class Notes(unittest.TestCase):
    def test_names(self):
        self.assertEqual(m.parse_chord('F#:7'), (6, '7'))
        self.assertEqual(m.parse_chord('Bb:hdim7'), (10, 'hdim7'))
        self.assertEqual(m.style_of('04_Jazz2-110-Bb_comp'), 'Jazz')
        self.assertEqual(m.style_of('04_SS3-98-C_comp'), 'SS')

    def test_note_near(self):
        self.assertEqual(m.note_near(4, 28), 28)  # E1
        self.assertEqual(m.note_near(3, 28), 39)  # D#2: the highest in the octave from E1

    def test_root_bass_plays_each_root_on_beats_1_and_3(self):
        notes = m.bass_part(BEATS, CHORDS, 'Rock', m.random.Random(1), root_only=True)
        self.assertEqual([(t, midi) for t, _, midi, _ in notes], [(0.0, 36), (1.0, 36), (2.0, 33), (3.0, 33)])
        self.assertTrue(all(end <= m.next_change(CHORDS, t) for t, end, _, _ in notes))

    def test_every_part_is_in_time_and_in_range(self):
        for style in m.PROGRAMS:
            parts = m.parts(BEATS, CHORDS, KEY, style, seed='test')
            for name, notes in parts.items():
                self.assertTrue(notes, f'{style} {name} is empty')
                for t, end, midi, velocity in notes:
                    self.assertTrue(0 <= t < BEATS[-1][0], f'{style} {name} at {t}')
                    self.assertTrue(end is None or t < end, f'{style} {name} ends before it starts')
                    self.assertTrue(0 < velocity < 128 and 0 <= midi < 128)
            self.assertTrue(all(28 <= midi < 60 for _, _, midi, _ in parts['bass']), style)
            self.assertTrue(all(60 <= midi < 96 for _, _, midi, _ in parts['keys']), style)
            self.assertTrue(all(67 <= midi < 85 for _, _, midi, _ in parts['melody']), style)

    def test_keys_follow_the_chords_with_extensions(self):
        notes = m.keys_part(BEATS, CHORDS, 'Rock', m.random.Random(1))
        first = {midi % 12 for t, _, midi, _ in notes if t < 2.0}
        second = {midi % 12 for t, _, midi, _ in notes if t >= 2.0}
        self.assertEqual(first, {4, 7, 11, 2})   # E G B D: C with its 7th and 9th, no root
        self.assertEqual(second, {0, 4, 7, 11})  # C E G B: A minor with its 7th and 9th

    def test_melody_stays_in_the_key(self):
        notes = m.melody_part(BEATS * 1, CHORDS, KEY, m.random.Random(3))
        self.assertTrue(classes(notes) <= set(m.MAJOR))

    def test_same_seed_same_parts(self):
        self.assertEqual(m.parts(BEATS, CHORDS, KEY, 'Funk', 'a'), m.parts(BEATS, CHORDS, KEY, 'Funk', 'a'))
        self.assertNotEqual(m.parts(BEATS, CHORDS, KEY, 'Funk', 'a'), m.parts(BEATS, CHORDS, KEY, 'Funk', 'b'))


if __name__ == '__main__':
    unittest.main()
