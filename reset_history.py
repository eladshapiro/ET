"""Reset realTime history without launching the pipeline.

Mirrors the `r` branch in main.py:185-228 exactly: backs up the polygon + ignore
files, sends the rest of outResults/realTime to trash, recreates the dir, and
restores the preserved files. Safe to run multiple times. Use this between
pipeline runs (especially when a previous run was killed and crashWatchdog
would otherwise cause main.py to auto-continue without prompting).
"""
import os
import shutil
from pathlib import Path

from send2trash import send2trash

PRESERVE_GLOBS = [
    'sensor_*/Data/ignore_areas.pkl',
    'sensor_*/Data/polygons.json',
    'sensor_*/Data/polygon_mask.npy',
    'sensor_*/Data/ignore_polygons.json',
]


def reset_history():
    with open('basePath.txt', 'r') as f:
        main_folder = f.readline().strip()

    results_dir = Path(main_folder) / 'outResults' / 'realTime'
    if not results_dir.exists():
        print(f'[reset_history] {results_dir} does not exist, nothing to reset')
        return

    backup_root = Path(str(results_dir) + '__ignore_areas_tmp')
    backups = []
    for pattern in PRESERVE_GLOBS:
        for preserve_file in results_dir.glob(pattern):
            rel_path = preserve_file.relative_to(results_dir)
            backup_file = backup_root / rel_path
            backup_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(preserve_file, backup_file)
            backups.append((backup_file, rel_path))

    print(f'[reset_history] preserved {len(backups)} files: '
          f'{[str(p) for _, p in backups]}')

    send2trash(str(results_dir))
    os.makedirs(results_dir, exist_ok=True)

    for backup_file, rel_path in backups:
        restore_path = results_dir / rel_path
        restore_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(backup_file), str(restore_path))

    if backup_root.exists():
        shutil.rmtree(backup_root, ignore_errors=True)

    print('[reset_history] reset complete')


if __name__ == '__main__':
    reset_history()
