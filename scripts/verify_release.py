"""Dependency-free checks of the curated source tree (no hardware/network access)."""
import ast
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
SKIP={'.git','.venv','__pycache__','.pytest_cache','build','dist','install','log'}
errors=[]
count=0
for path in ROOT.rglob('*'):
    if not path.is_file() or any(p in SKIP for p in path.relative_to(ROOT).parts):
        continue
    count+=1
    try:
        if path.suffix=='.py':
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        elif path.suffix=='.json':
            json.loads(path.read_text(encoding='utf-8-sig'))
        elif path.suffix=='.md':
            text=path.read_text(encoding='utf-8-sig')
            for link in re.findall(r'\]\(([^\s)]+)\)',text):
                if '://' in link or link.startswith('#'):continue
                if not (path.parent/link.split('#')[0]).exists():
                    errors.append(f'{path.relative_to(ROOT)}: missing link {link}')
        if path.stat().st_size>25_000_000:
            errors.append(f'Oversized release file: {path.relative_to(ROOT)}')
        if path.suffix in {'.pt','.pth','.ckpt','.bag','.mcap','.exe','.dll'}:
            errors.append(f'Excluded artifact: {path.relative_to(ROOT)}')
        if any(part in {'completed_runs','robot_sessions','executed_code'} for part in path.relative_to(ROOT).parts):
            errors.append(f'Private or duplicate archive: {path.relative_to(ROOT)}')
    except (SyntaxError,UnicodeError,ValueError) as exc:
        errors.append(f'{path.relative_to(ROOT)}: {exc}')
if errors:
    raise SystemExit('\n'.join(errors))
print(f'PASS: {count} release files; Python syntax, JSON, Markdown links and artifact limits.')
