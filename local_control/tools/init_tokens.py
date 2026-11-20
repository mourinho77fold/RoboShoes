"""Create this checkout's private server tokens without contacting hardware."""
from pathlib import Path
import os
import secrets

directory = Path(__file__).resolve().parents[2] / '.secrets'
directory.mkdir(mode=0o700, exist_ok=True)
for name in ('arm.token', 'camera.token'):
    try:
        fd = os.open(directory / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        print('保留已有文件：', name)
    else:
        with os.fdopen(fd, 'w') as handle:
            handle.write(secrets.token_urlsafe(32) + '\n')
        print('已创建私有文件：', name)
