"""Local RPC replay: real Pi, scripted OpenAI-compatible localhost, trusted CPU fixture."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch

import bench
import session

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / 'example/solution.py'


@contextmanager
def provider():
    calls = []

    class Stub(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            tools = sorted(t['function']['name'] for t in req.get('tools', []))
            last = req['messages'][-1]
            calls.append((tools, last['role'], last['content']))
            if len(calls) == 1:
                args = json.dumps({'path': 'solution.py', 'content': FIXTURE.read_text()})
                delta = {'tool_calls': [{'index': 0, 'id': 'call_1', 'type': 'function',
                                         'function': {'name': 'write', 'arguments': args}}]}
                finish = 'tool_calls'
            else:
                delta = {'content': 'Fixture response.'}
                finish = 'stop'
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            for change, reason in [({'role': 'assistant'}, None), (delta, None), ({}, finish)]:
                chunk = {'id': f'chatcmpl-{len(calls)}', 'model': 'fixture', 'object': 'chat.completion.chunk',
                         'choices': [{'index': 0, 'delta': change, 'finish_reason': reason}]}
                if reason:
                    chunk['usage'] = {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}
                self.wfile.write(('data: ' + json.dumps(chunk) + '\n\n').encode())
            self.wfile.write(b'data: [DONE]\n\n')

    with HTTPServer(('127.0.0.1', 0), Stub) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port, calls
        finally:
            server.shutdown()
            thread.join()


def drive_fixture(command, env, work, output):
    version = subprocess.check_output([*command, '--version'], env=env, cwd=work, text=True, timeout=15)
    if version.strip() != '1.9.0':
        raise RuntimeError(f'unexpected Pi: {version.strip()}')
    with provider() as (port, calls):
        config = {'providers': {'pilot': {'baseUrl': f'http://127.0.0.1:{port}/v1',
                                          'api': 'openai-completions', 'apiKey': 'local-fixture',
                                          'models': [{'id': 'fixture'}]}}}
        config_dir = Path(env['PI_CODING_AGENT_DIR'])
        config_dir.mkdir(exist_ok=True)
        (config_dir / 'models.json').write_text(json.dumps(config))
        stats = session.run([*command[:-1], *session.pi_command(command[-1], 'pilot/fixture')], env, work, output,
                            (work / 'TASK.md').read_text(), 45)
    assert len(calls) == 4 and all(t == sorted(session.TOOLS.split(',')) for t, _, _ in calls), calls[0][0]
    assert calls[1][1] == 'tool' and all('Continue.' in str(c[-1]) for c in calls[2:])
    assert stats['reason'] == 'unchanged_submission' and stats['continues'] == 2
    assert stats['messages'] == 4 and stats['tools'] == 1
    assert stats['usage']['totalTokens'] == 60, stats['usage']
    digest = stats['snapshots'][-1]['sha256']
    source = (output / 'snapshots' / (digest + '.py')).read_bytes()
    # Never execute arbitrary participant code as the local test user.
    if source != FIXTURE.read_bytes():
        raise RuntimeError('unexpected submission')
    return source, stats, digest, version.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pi', default=shutil.which('pi'))
    args = parser.parse_args()
    if os.geteuid() == 0 or not args.pi:
        parser.error('run as an unprivileged user with Pi 1.9.0')
    torch.set_num_threads(2)
    base = HERE / '.tmp'
    base.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(dir=base, prefix='demo-'))
    with tempfile.TemporaryDirectory(dir=output) as private:
        home = Path(private)
        work = home / 'work'
        work.mkdir()
        shutil.copyfile(HERE / 'example/TASK.md', work / 'TASK.md')
        shutil.copyfile(HERE / 'example/starter.py', work / 'solution.py')
        env = dict(HOME=private, TMPDIR=private, PI_CODING_AGENT_DIR=str(home / 'pi'),
                   PATH=os.environ['PATH'], LANG='en_US.UTF-8', OMP_NUM_THREADS='2', PI_OFFLINE='1')
        _, stats, digest, version = drive_fixture([args.pi], env, work, output)
    report = bench.evaluate(output / 'snapshots' / (digest + '.py'), 'cpu')
    report.update(mode='scripted-fixture', pi=version, snapshot=digest)
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Artifacts:', output)
    print('Messages:', stats['messages'], 'tools:', stats['tools'], 'continues:', stats['continues'])
    print('Correctness:', report['passed'])
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
