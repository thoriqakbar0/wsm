import unittest

from wsm.edits.stopping import boundary, outcome, two_messages


class StoppingTests(unittest.TestCase):
    def test_align_generated_tokens(self):
        pieces = ['"Mbah, ', 'kulo sampun nedha.', '"', '\n\n', '"Mbah, ', 'kulo sampun nedha.', '"']
        decode = lambda ids: ''.join(pieces[i] for i in ids)
        ids = list(range(len(pieces)))
        self.assertEqual(boundary(ids, decode), 3)
        with self.assertRaisesRegex(ValueError, "occurrence"):
            boundary(ids, decode, 'nedha."')
        self.assertEqual(boundary(ids, decode, 'nedha."', 2), 7)
        with self.assertRaisesRegex(ValueError, "inside"):
            boundary(ids, decode, "Mbah", 1)

    def test_exact_ending(self):
        parent = [[2, 0], [1, 3, 4, 6]]
        clean = [[2, 0], [1, 3, 0]]
        self.assertTrue(outcome(parent, clean, 2, 0, True)["passed"])
        for last in ([1, 3], [1, 0], [1, 3, 4, 0], [2, 3, 0]):
            self.assertFalse(outcome(parent, [parent[0], last], 2, 0, True)["passed"])
        self.assertFalse(outcome(parent, clean, 2, 0, False)["passed"])
        self.assertFalse(outcome(parent, [[0], clean[1]], 2, 0, True)["passed"])

    def test_friend_message_required(self):
        first = '"Mbah, kulo sampun nedha."'
        self.assertFalse(two_messages(first))
        self.assertFalse(two_messages(first + first))
        self.assertTrue(two_messages(first + '\n"Aku wis mangan."'))
