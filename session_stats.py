"""Aggregate a completed, linear Pi JSONL session. No transcript fields are copied."""

import argparse
import json
import math
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path


# Never use arbitrary tool names, error messages or extension payloads as output keys.
TOOLS = {'bash', 'read', 'edit', 'write', 'bg_jobs', 'grep', 'find', 'web_search',
         'fetch_content', 'get_search_content', 'codemode', 'tool_search'}
TOKENS = ('input', 'output', 'cacheRead', 'cacheWrite', 'reasoning')
HALF_HOUR = timedelta(minutes=30)
MILLISECOND = timedelta(milliseconds=1)


def usage_summary(records):
    uses = [r['usage'] for r in records if r.get('usage') is not None]
    result = {'records': len(records), 'missing_usage': len(records) - len(uses)}
    for key in TOKENS:
        values = [u[key] for u in uses if key in u]
        if any(type(n) is not int or n < 0 for n in values):
            raise ValueError('invalid token count')
        result[key] = sum(values) if values else None
    costs = [u['cost']['total'] for u in uses if (u.get('cost') or {}).get('total') is not None]
    if any(type(n) not in (int, float) or not math.isfinite(n) or n < 0 for n in costs):
        raise ValueError('invalid cost')
    result['missing_cost'] = len(records) - len(costs)
    result['estimated_usd'] = round(math.fsum(costs), 9) if costs else None
    return result


def summarize(rows):
    """Use entry timestamps, not provider timestamps or the time the file was created."""
    events = []
    parent = None
    for row in rows:
        if row['type'] == 'session':
            if events:
                raise ValueError('multiple sessions')
            continue
        if row.get('parentId') != parent:
            raise ValueError('branched or incomplete log')
        parent = row['id']
        stamp = datetime.fromisoformat(row['timestamp'].replace('Z', '+00:00'))
        if stamp.tzinfo is None or (events and stamp < events[-1][0]):
            raise ValueError('invalid timestamp order')
        msg = row['message'] if row['type'] == 'message' else {}
        events.append((stamp, row, msg))

    start = next(i for i, (_, _, msg) in enumerate(events) if msg.get('role') == 'user')
    events = events[start:]
    first, last = events[0][0], events[-1][0]
    final = events[-1][2]
    if final.get('role') != 'assistant' or final.get('stopReason') != 'stop':
        raise ValueError('expected a completed session')

    tools, roles = Counter(), Counter()
    assistants, compactions, gaps = [], [], []
    buckets = {}
    completions = errors = stops = 0
    for i, (stamp, row, msg) in enumerate(events):
        minute = ((stamp - first) // HALF_HOUR) * 30
        bucket = buckets.setdefault(minute, dict(start_minute=minute, assistant=0, calls=0,
                                                 compactions=0, completions=0))
        role = msg.get('role')
        roles[role] += 1
        if role == 'assistant':
            assistants.append(msg)
            bucket['assistant'] += 1
            errors += msg.get('stopReason') == 'error'
            stops += msg.get('stopReason') == 'stop'
            for block in msg['content']:
                if block['type'] == 'toolCall':
                    name = block['name']
                    tools[name if name in TOOLS else 'other'] += 1
                    bucket['calls'] += 1
        elif row['type'] == 'compaction':
            compactions.append(row)
            bucket['compactions'] += 1
        elif row['type'] == 'custom_message' and row.get('customType') == 'tmux-bash-completion':
            completions += 1
            bucket['completions'] += 1
            prev_time, _, prev_msg = events[i - 1]
            if prev_msg.get('role') == 'assistant' and prev_msg.get('stopReason') == 'stop':
                gaps.append((stamp - prev_time) // MILLISECOND)

    return {
        'wall_ms': (last - first) // MILLISECOND,
        'user_messages': roles['user'], 'assistant_stops': stops, 'assistant_errors': errors,
        'tool_calls': sum(tools.values()), 'tools': dict(tools), 'tool_results': roles['toolResult'],
        'background_completions': completions, 'stop_to_completion_ms': gaps,
        'assistant': usage_summary(assistants), 'compaction': usage_summary(compactions),
        'combined': usage_summary(assistants + compactions),
        'activity': list(buckets.values()),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    args = parser.parse_args()
    try:
        with args.session.open(encoding='utf-8') as stream:
            report = summarize(json.loads(line) for line in stream if line.strip())
    except (OSError, ValueError, TypeError, KeyError, AttributeError, StopIteration, OverflowError):
        parser.error('expected one complete, unbranched Pi JSONL session ending in a normal stop')
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
