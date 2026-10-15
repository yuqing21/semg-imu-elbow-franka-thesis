"""Check a source-only release without importing hardware/model dependencies."""
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_DIRS = {'.venv', 'venv', '.local_keys', 'newdata', 'datasets', 'source_logs'}
FORBIDDEN_EXTS = {'.pt', '.pth', '.ckpt', '.onnx', '.exe', '.dll', '.npz', '.npy',
                  '.csv', '.tsv', '.jsonl', '.bag', '.db3', '.mcap', '.pem', '.key'}
TEXT_EXTS = {'.py', '.md', '.json', '.yaml', '.yml', '.toml', '.xml', '.cfg', '.txt', '.ino'}
SECRET_PATTERNS = [r'gh[pousr]_[A-Za-z0-9]{30,}', r'github_pat_[A-Za-z0-9_]{40,}',
                   r'AKIA[0-9A-Z]{16}', r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----']


def main():
    errors, manifest, python_files = [], [], 0
    for file in sorted(ROOT.rglob('*')):
        if not file.is_file():
            continue
        relative = file.relative_to(ROOT)
        if any(p in {'.git', '__pycache__', '.pytest_cache', '.cache'} for p in relative.parts):
            continue
        if any(p in FORBIDDEN_DIRS for p in relative.parts) or file.suffix.lower() in FORBIDDEN_EXTS:
            errors.append(f'Forbidden artifact: {relative.as_posix()}')
        if file.name in {'device_config.json', 'config.hardware.yaml'}:
            errors.append(f'Private config: {relative.as_posix()}')
        payload = file.read_bytes()
        if file.suffix.lower() in TEXT_EXTS:
            text = payload.decode('utf-8-sig')
            for pattern in SECRET_PATTERNS:
                if re.search(pattern, text):
                    errors.append(f'Potential credential: {relative.as_posix()}')
            if file.suffix == '.py':
                try:
                    compile(text, str(relative), 'exec')
                    python_files += 1
                except SyntaxError as exc:
                    errors.append(f'Python syntax: {relative.as_posix()}:{exc.lineno}: {exc.msg}')
        manifest.append({'path': relative.as_posix(), 'bytes': len(payload),
                         'sha256': hashlib.sha256(payload).hexdigest()})
    print(json.dumps({'files': len(manifest), 'python_files_checked': python_files,
                      'total_bytes': sum(f['bytes'] for f in manifest), 'errors': errors}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
