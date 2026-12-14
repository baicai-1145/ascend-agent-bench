"""Pi 1.9 RPC session driver for the synchronous-tool pilot (POSIX)."""
import hashlib
import json
import math
import os
import selectors
import signal
import stat
import subprocess
import time
from contextlib import contextmanager


MAX_SOURCE = 2 << 20
TOOLS = 'read,write,edit,bash'
CHECKPOINTS = (900, 1800, 3600, 7200, 14400, 28800, 43200)


def read_regular(directory, name, limit):
    # directory's parent must be controller-owned; never follow a submitted symlink.
    parent = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
        with os.fdopen(fd, 'rb') as f:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError(f'not a private regular file: {name}')
            data = f.read(limit + 1)
            if len(data) > limit or len(data) != info.st_size:
                raise ValueError(f'oversized or changing file: {name}')
            return data
    finally:
        os.close(parent)


@contextmanager
def process(command, **kwargs):
    with subprocess.Popen(command, start_new_session=True, **kwargs) as child:
        try:
            yield child
        finally:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait(timeout=10)


def pi_command(pi, model):
    return [pi, '--mode', 'rpc', '--no-session', '--no-extensions', '--no-mcp',
            '--no-context-files', '--no-skills', '--no-prompt-templates', '--no-themes',
            '--no-approve', '--offline', '--tools', TOOLS, '--model', model]


def run(command, env, work, output, prompt, budget, idle_limit=2, checkpoints=CHECKPOINTS):
    if not math.isfinite(budget) or budget <= 0 or idle_limit < 1:
        raise ValueError('invalid session limits')
    snapshots = output / 'snapshots'
    snapshots.mkdir(mode=0o700)
    ledger = {'budget_s': budget, 'timing': 'wall', 'continues': 0, 'messages': 0,
              'tools': 0, 'first_stop_s': None, 'snapshots': [], 'usage': {}, 'reason': 'error'}
    due = [t for t in checkpoints if 0 < t < budget]
    start = time.monotonic()

    def elapsed():
        return time.monotonic() - start

    def save(label):
        entry = {'label': label, 'wall_s': elapsed()}
        try:
            source = read_regular(work, 'solution.py', MAX_SOURCE)
        except (OSError, ValueError) as e:
            entry['invalid'] = str(e)
        else:
            digest = hashlib.sha256(source).hexdigest()
            entry['sha256'] = digest
            dest = snapshots / (digest + '.py')
            if not dest.exists():
                dest.write_bytes(source)
        ledger['snapshots'].append(entry)
        return entry.get('sha256')

    previous = save('initial')
    idle = 0
    status = None
    open_tools = set()
    buffer = bytearray()
    with (output / 'events.jsonl').open('x') as log, (output / 'pi.stderr').open('xb') as err:
        def record(event):
            print(json.dumps({'wall_s': elapsed(), 'event': event}, ensure_ascii=False), file=log, flush=True)

        try:
            with process(command, cwd=work, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=err, umask=0o077) as pi, selectors.DefaultSelector() as selector:
                selector.register(pi.stdout, selectors.EVENT_READ)

                def send(message):
                    request = {'type': 'prompt', 'id': str(ledger['continues']), 'message': message}
                    record(request)
                    pi.stdin.write((json.dumps(request) + '\n').encode())
                    pi.stdin.flush()

                send(prompt)
                while True:
                    now = elapsed()
                    if now >= budget:
                        ledger['reason'] = 'budget'
                        break
                    if due and now >= due[0]:
                        save(f'{due.pop(0)}s')
                        continue
                    if b'\n' not in buffer:
                        if not selector.select((due[0] if due else budget) - now):
                            continue
                        chunk = os.read(pi.stdout.fileno(), 65536)
                        if not chunk:
                            raise RuntimeError('Pi exited before settlement; see pi.stderr')
                        buffer.extend(chunk)
                        if len(buffer) > 32 << 20:
                            raise ValueError('RPC line too large')
                        continue
                    line, _, buffer = buffer.partition(b'\n')
                    event = json.loads(line)
                    kind = event['type']
                    if kind != 'message_update':
                        record(event)
                    if kind == 'response':
                        if not event['success'] or event.get('data', {}).get('disposition') == 'handled':
                            raise RuntimeError('Pi rejected or intercepted prompt; see events.jsonl')
                    elif kind == 'tool_execution_start':
                        open_tools.add(event['toolCallId'])
                        ledger['tools'] += 1
                    elif kind == 'tool_execution_end':
                        open_tools.discard(event['toolCallId'])
                    elif kind == 'message_end' and event['message']['role'] == 'assistant':
                        msg = event['message']
                        status = msg['stopReason']
                        ledger['messages'] += 1
                        usage = msg.get('usage', {})
                        totals = ledger['usage']
                        for k in ('input', 'output', 'cacheRead', 'cacheWrite', 'totalTokens'):
                            if k in usage:
                                totals[k] = totals.get(k, 0) + usage[k]
                        if 'total' in usage.get('cost', {}):
                            totals['pi_cost'] = totals.get('pi_cost', 0) + usage['cost']['total']
                    elif kind == 'agent_settled':
                        if event.get('aborted') or open_tools or status not in ('stop', 'length'):
                            raise RuntimeError(f'abnormal Pi settlement: {status}')
                        if ledger['first_stop_s'] is None:
                            ledger['first_stop_s'] = elapsed()
                        current = save('settled')
                        idle = idle + 1 if current == previous else 0
                        previous = current
                        if idle >= idle_limit:
                            ledger['reason'] = 'unchanged_submission'
                            break
                        if elapsed() >= budget:
                            ledger['reason'] = 'budget'
                            break
                        status = None
                        ledger['continues'] += 1
                        send('Continue.')
        finally:
            ledger['wall_s'] = elapsed()
            save('final')
            (output / 'session.json').write_text(json.dumps(ledger, indent=2) + '\n')
    return ledger
