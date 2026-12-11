// Atomic external-owner v3, shared with the hosted Strata packaging recipe.
export const strataOwnerPatch = String.raw`"""Fail-closed, hash-recorded Control overlay for Atomic-owned model residency."""
import hashlib
from pathlib import Path

HELPER = Path(__file__).with_name('atomic_owner_runtime.py').read_text(encoding='utf-8')
ANCHOR = '''        if self.loaded() and not self._vision_down():
            return
        hook_failed = None
'''
REPLACEMENT = '''        if self.loaded() and not self._vision_down():
            return
        from strata_control.atomic_owner import enabled as atomic_owner_enabled
        if atomic_owner_enabled():
            raise EngineDied("Atomic owns model residency; reload the model through Atomic after the engine or vision process stops")
        hook_failed = None
'''

def apply(control):
    root = Path(control)
    target = root / 'strata_control/atomic_owner.py'
    if target.exists():
        raise ValueError('Atomic owner overlay is already present')
    import_anchor = 'import subprocess\n'
    import_replacement = import_anchor + 'from strata_control.atomic_owner import popen as atomic_popen\n'
    replacements = {
        'serve/server.py': [(ANCHOR, REPLACEMENT, 1)],
        'strata_control/runtime.py': [
            (import_anchor, import_replacement, 1),
            ('proc = subprocess.Popen(command,', 'proc = atomic_popen("owner", name, command,', 1),
            ('self.child = subprocess.Popen([sys.executable, "-m", "serve.server", *server_args],',
             'self.child = atomic_popen("server", self.name, [sys.executable, "-m", "serve.server", *server_args],', 2),
        ],
        'serve/lifeline.py': [
            ('    except OSError:\n        return\n    with _watchers_lock:\n',
             '    except OSError:\n        from strata_control.atomic_owner import enabled\n        if enabled():\n            child.kill()\n            child.wait(timeout=30)\n            raise\n        return\n    with _watchers_lock:\n', 1),
            (import_anchor, import_replacement, 1),
            ('watcher = subprocess.Popen([sys.executable, "-S", "-c", _WATCHER, str(child.pid), _start_token(child.pid)],',
             'watcher = atomic_popen("guardian", os.environ.get("STRATA_RUNTIME_PROFILE"), [sys.executable, "-S", "-c", _WATCHER, str(child.pid), _start_token(child.pid)],', 1),
            ('child = _the_anchor().call(lambda: subprocess.Popen(args, **kw))',
             'child = _the_anchor().call(lambda: atomic_popen(role, os.environ.get("STRATA_RUNTIME_PROFILE"), args, **kw))', 1),
            ('child = subprocess.Popen(args, **kw)',
             'child = atomic_popen(role, os.environ.get("STRATA_RUNTIME_PROFILE"), args, **kw)', 1),
        ],
    }
    staged = []
    sha = lambda value: hashlib.sha256(value).hexdigest()
    for relative, edits in replacements.items():
        path = root / relative
        before = path.read_bytes()
        source = before.decode('utf-8')
        for anchor, replacement, count in edits:
            if source.count(anchor) != count:
                raise ValueError(f'Pinned Control anchor changed in {relative}; review the Atomic overlay')
            source = source.replace(anchor, replacement)
        after = source.encode('utf-8')
        staged.append((path, after, {'path': 'control/' + relative,
                                   'upstream_sha256': sha(before), 'patched_sha256': sha(after)}))
    for path, after, _ in staged:
        path.write_bytes(after)
    target.write_text(HELPER, encoding='utf-8', newline='\n')
    return {'id': 'atomic-external-owner-v3', **staged[0][2],
            'files': [record for _, _, record in staged],
            'helper': 'control/strata_control/atomic_owner.py', 'helper_sha256': sha(HELPER.encode())}
`

export const strataOwnerRuntime = String.raw`"""Atomic's external-owner contract. Standalone Strata keeps upstream behavior."""
import json
import os
import re
import subprocess
import uuid

OWNER_CONTRACT = 3


def enabled():
    return os.environ.get('STRATA_ATOMIC_OWNER') == '1'


def _write(path, row):
    from strata_control import private_files
    temporary = path.with_suffix('.' + uuid.uuid4().hex + '.tmp')
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            private_files.restrict_to_current_user(temporary, directory=False)
            json.dump(row, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def popen(role, profile, *args, **kwargs):
    """Record launch intent before Popen, then identity before returning the child to its caller.

    A crash between the two writes leaves 'launching', which is explicitly unproven. Records
    are retained after exit: the core, not a best-effort reaper, decides when this scope is free.
    """
    if not enabled():
        return subprocess.Popen(*args, **kwargs)
    if not isinstance(profile, str) or not re.fullmatch(r'atomic-[a-f0-9]{32}', profile):
        raise ValueError('Atomic-owned processes require an Atomic scope profile')
    if role not in ('owner', 'server', 'engine', 'vision', 'guardian'):
        raise ValueError('Unknown Atomic process role')
    from strata_control import paths, procs, private_files
    parent_pid = os.getpid()
    parent_token = procs.start_token(parent_pid)
    if not parent_token:
        raise OSError('Atomic could not identify the process launching a child')
    directory = paths.state_base() / 'atomic-processes' / profile
    private_files.private_mkdir(directory, parents=True, exist_ok=True)
    if directory.is_symlink():
        raise OSError('Atomic process ledger is redirected')
    path = directory / (uuid.uuid4().hex + '.json')
    row = {'schema': 1, 'profile': profile, 'role': role, 'phase': 'launching',
           'parent': {'pid': parent_pid, 'token': parent_token}}
    _write(path, row)
    try:
        child = subprocess.Popen(*args, **kwargs)
    except BaseException:
        row['phase'] = 'not-started'
        _write(path, row)
        raise
    try:
        token = procs.start_token(child.pid)
        command = procs.command_line(child.pid)
        if not token or not command:
            raise OSError('Atomic could not identify a newly launched child')
        row.update(phase='owned', pid=child.pid, token=token, cmd=command)
        _write(path, row)
    except BaseException:
        # No unrecorded child may escape a failed write. If kill/wait fails, retain the pending
        # receipt and propagate the error: the core keeps its GPU claim until it has proof.
        child.kill()
        child.wait(timeout=30)
        row.update(phase='exited', pid=child.pid)
        _write(path, row)
        raise
    return child
`
