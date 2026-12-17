"""Production scheduler transport with a CPU-only RankExecution fixture."""
import os
import signal
import subprocess
import sys
import time

binary = sys.argv[1]
for tp, dp in ((1, 1), (2, 1), (2, 2), (4, 2), (4, 4), (8, 2), (8, 4), (8, 8)):
    for local in ((0,) if dp == 1 else (0, 1)):
        subprocess.run([binary, str(tp), str(dp), str(local), '0'], check=True, timeout=60)
        # HiCache: per-shard cache/storage groups, world sizing group and
        # one storage-control reply per shard.
        subprocess.run([binary, str(tp), str(dp), str(local), '0', '1'], check=True, timeout=60)
# Rank 0 initializing its device longer than the 3 s consensus timeout (within
# the 30 s startup timeout) must not time out the followers' rendezvous.
slow = dict(os.environ, QVAC_GRID_TEST_RANK_ZERO_DELAY_MS='5000')
for tp, dp in ((2, 1), (4, 2)):
    subprocess.run([binary, str(tp), str(dp), '0', '0'], check=True, timeout=60, env=slow)
# A worker dying must stop every shard and fail the frontend process.
for local in (0, 1):
    result = subprocess.run([binary, '4', '2', str(local), '1'],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=45)
    print(result.stdout, end='')
    assert result.returncode == -signal.SIGQUIT, result.returncode
    pids = next(line.split()[1:] for line in result.stdout.splitlines() if line.startswith('PIDS '))
    for _ in range(100):
        live = []
        for pid in pids:
            try:
                # A transient zombie has released all serving resources.
                with open(f'/proc/{pid}/stat') as stream:
                    if stream.read().split()[2] != 'Z':
                        live.append(pid)
            except (FileNotFoundError, ProcessLookupError):
                pass
        if not live:
            break
        time.sleep(.05)
    assert not live, f'orphan workers: {live}'

def live_workers():
    """Non-zombie fixture rank workers (children re-parented after a failure)."""
    live = []
    for entry in os.listdir('/proc'):
        if not entry.isdigit():
            continue
        try:
            with open(f'/proc/{entry}/cmdline', 'rb') as stream:
                argv = stream.read().split(b'\0')
            with open(f'/proc/{entry}/stat') as stream:
                state = stream.read().rsplit(')', 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError, IndexError):
            continue
        if argv[0] == binary.encode() and b'--architecture' in argv and state != 'Z':
            live.append(entry)
    return live


# Rank 0 failing during startup (as a CUDA graph capture failure does) must
# fail the launch promptly with its error and leave no worker behind. With DP
# attention this hung in the parent's teardown.
for tp, dp in ((2, 1), (4, 2), (8, 8)):
    try:
        result = subprocess.run([binary, str(tp), str(dp), '0', '2'],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=60)
    except subprocess.TimeoutExpired as error:
        print(error.stdout or '', end='')
        raise AssertionError(f'TP{tp} DP{dp}: startup failure hung the parent') from None
    print(result.stdout, end='')
    # The constructor throws (the rank's error, or its exit if seen first).
    assert result.returncode == 1, result.returncode
    assert 'did not fail the group constructor' not in result.stdout
    assert 'fixture startup failure' in result.stdout, 'startup error not reported'
    for _ in range(100):
        live = live_workers()
        if not live:
            break
        time.sleep(.05)
    assert not live, f'TP{tp} DP{dp}: orphan workers after a startup failure: {live}'

# The frontend killed outright (SIGKILL: no shutdown path runs) must take its
# ranks with it rather than leave them holding their devices.
for tp, dp in ((2, 1), (4, 2)):
    frontend = subprocess.Popen([binary, str(tp), str(dp), '0', '3'],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    pids = []
    for line in frontend.stdout:
        print(line, end='')
        if line.startswith('PIDS '):
            pids = line.split()[1:]
            break
    assert len(pids) == tp, f'TP{tp} DP{dp}: no worker pids before the kill'
    frontend.kill()
    frontend.wait(timeout=30)
    for _ in range(200):
        live = [pid for pid in live_workers() if pid in pids]
        if not live:
            break
        time.sleep(.05)
    assert not live, f'TP{tp} DP{dp}: orphan workers after the frontend was killed: {live}'
print('PASS: independent shard requests, grammar, controls, flush, HiCache groups and '
      'storage controls, shutdown, rank failure, startup failure and a killed frontend')
