"""Optional explicit download of pinned official model weights for retraining."""
from pathlib import Path
import sys,json,hashlib
from huggingface_hub import snapshot_download
root=Path(__file__).parent
revision=json.loads((root/'qwen/revision.json').read_text(encoding='utf-8'))
dest=Path(sys.argv[1]) if len(sys.argv)>1 else root/'Qwen3-1.7B'
checks=(root/'qwen/sha256.txt').read_text(encoding='utf-8').splitlines()
files={line.split()[1].split('/')[-1]:line.split()[0] for line in checks}
snapshot_download(repo_id=revision['model'],revision=revision['sha'],allow_patterns=list(files),local_dir=dest)
for name,sha in files.items():
    with (dest/name).open('rb') as fp:
        assert hashlib.file_digest(fp,'sha256').hexdigest()==sha,name
print('Verified',dest.resolve())
