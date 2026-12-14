import json
from pathlib import Path
import unittest

from session_stats import summarize


SECRET = 'never-export-this'


def session():
    messages = [
        ('message', {'message': {'role': 'user', 'content': SECRET}}),
        ('message', {'message': {
            'role': 'assistant', 'stopReason': 'toolUse',
            'content': [{'type': 'thinking', 'thinking': SECRET},
                        {'type': 'toolCall', 'name': 'bash', 'arguments': {'command': SECRET}},
                        {'type': 'toolCall', 'name': SECRET}],
            'usage': {'input': 10, 'output': 4, 'reasoning': 3, 'cacheRead': 90,
                      'cost': {'total': 0.1}},
        }}),
        ('message', {'message': {'role': 'toolResult', 'content': SECRET}}),
        ('message', {'message': {'role': 'assistant', 'stopReason': 'stop', 'content': []}}),
        ('custom_message', {'customType': 'tmux-bash-completion', 'content': SECRET}),
        ('compaction', {'summary': SECRET, 'usage': {'input': 30, 'output': 7,
                                                    'cost': {'total': 0.2}}}),
        ('message', {'message': {'role': 'assistant', 'stopReason': 'stop',
                                 'content': [{'type': 'text', 'text': SECRET}]}}),
    ]
    rows = [{'type': 'session', 'cwd': SECRET}]
    for i, (kind, fields) in enumerate(messages):
        rows.append(dict(type=kind, id=str(i), parentId=str(i - 1) if i else None,
                         timestamp=f'2025-01-01T10:{i * 5:02}:00.000Z', **fields))
    return rows


class SessionStatsTests(unittest.TestCase):
    def test_only_aggregate_fields(self):
        report = summarize(session())
        self.assertNotIn(SECRET, json.dumps(report))
        self.assertEqual(report['tools'], {'bash': 1, 'other': 1})
        self.assertEqual(report['tool_results'], 1)  # Results and calls are distinct.
        self.assertEqual(report['wall_ms'], 1800000)
        self.assertEqual(report['stop_to_completion_ms'], [300000])
        self.assertEqual([b['assistant'] for b in report['activity']], [2, 1])

    def test_compaction_and_missing_usage(self):
        report = summarize(session())
        self.assertEqual(report['assistant']['input'], 10)
        self.assertEqual(report['compaction']['input'], 30)
        combined = report['combined']
        self.assertEqual(combined['output'], 11)  # Do not add reasoning again.
        self.assertEqual(combined['estimated_usd'], 0.3)
        self.assertEqual(combined['missing_usage'], 2)
        self.assertEqual(combined['missing_cost'], 2)
        self.assertIsNone(combined['cacheWrite'])

    def test_reject_incomplete_branched_or_invalid_usage(self):
        rows = session()
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        rows[3]['parentId'] = 'other-branch'
        with self.assertRaises(ValueError):
            summarize(rows)
        rows = session()
        rows[2]['message']['usage']['output'] = SECRET
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_published_totals_reconcile(self):
        path = Path(__file__).parent / 'docs' / 'pilot-stats.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(sum(data['tools'].values()), data['tool_calls'])
        for field in ('input', 'output', 'cacheRead', 'cacheWrite', 'reasoning', 'estimated_usd'):
            self.assertAlmostEqual(data['combined'][field],
                                   data['assistant'][field] + data['compaction'][field])
        for key, expected in [('calls', data['tool_calls']), ('assistant', data['assistant']['records']),
                              ('compactions', data['compaction']['records']),
                              ('completions', data['background_completions'])]:
            self.assertEqual(sum(b[key] for b in data['activity']), expected)


if __name__ == '__main__':
    unittest.main()
