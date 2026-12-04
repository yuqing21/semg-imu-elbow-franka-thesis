"""Verify shipped files only; creates no device connection or robot command."""
import hashlib
from pathlib import Path

root=Path(__file__).resolve().parents[1]
failures=[];count=0
for row in (root/'checksums.sha256').read_text(encoding='utf-8').splitlines():
    expected,name=row.split('  ',1)
    path=(root/name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        failures.append(name+' missing/invalid');continue
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual!=expected:failures.append(name+' changed')
    count+=1
if failures:
    raise SystemExit('\n'.join(failures))
print(f'OK: {count} shipped files match SHA256. Runtime-created files are not part of this manifest.')
