"""Заливка онлайн-версії на субдомен по FTP (explicit TLS).

    set FTP_HOST, FTP_USER, FTP_PASS, FTP_ROOT (корінь субдомену, наприклад /ees.yamayu.com.ua)
    python webapp/deploy_ees.py <каталог статичних даних data/>

Що їде на сервер
    webapp/hosting/*                 вхід за логіном і паролем, роздача файлів після входу
    webapp/frontend/dist-static/*    → app/       (збірка з VITE_STATIC=1)
    <каталог даних>/*.json, *.bin    → app/data/  (разом зі стиснутими копіями .gz)
Заливаються лише змінені файли (порівняння за розміром).
"""
from __future__ import annotations

import gzip
import os
import sys
from ftplib import FTP_TLS, error_perm
from pathlib import Path

HERE = Path(__file__).resolve().parent


def ensure(ftp: FTP_TLS, path: str):
    cur = ""
    for part in path.strip("/").split("/"):
        cur += "/" + part
        try:
            ftp.mkd(cur)
        except error_perm:
            pass


def remote_sizes(ftp: FTP_TLS, d: str) -> dict:
    try:
        return {Path(n).name: int(f.get("size", -1)) for n, f in ftp.mlsd(d) if f.get("type") == "file"}
    except error_perm:
        return {}


MANIFEST = HERE / ".deploy_manifest.json"   # md5 залитих файлів: порівняння за розміром пропускало index.html з тим самим розміром


def upload(ftp: FTP_TLS, local: Path, remote_dir: str, sizes: dict, data: bytes | None = None, name: str | None = None,
           manifest: dict | None = None) -> bool:
    import hashlib
    import io
    name = name or local.name
    blob = data if data is not None else local.read_bytes()
    key, digest = f"{remote_dir}/{name}", hashlib.md5(blob).hexdigest()
    if manifest is not None and manifest.get(key) == digest and sizes.get(name) == len(blob):
        return False
    ftp.storbinary(f"STOR {remote_dir}/{name}", io.BytesIO(blob))
    if manifest is not None:
        manifest[key] = digest
    return True


def main(data_dir: Path):
    root = os.environ.get("FTP_ROOT", "/ees.yamayu.com.ua").rstrip("/")
    ftp = FTP_TLS(os.environ["FTP_HOST"], timeout=120)
    ftp.login(os.environ["FTP_USER"], os.environ["FTP_PASS"])
    ftp.prot_p()
    plan: list[tuple[Path, str, bytes | None, str | None]] = []
    host = HERE / "hosting"
    for f in host.rglob("*"):
        if f.is_file():
            plan.append((f, f"{root}/{f.parent.relative_to(host).as_posix()}".rstrip("/.").replace("/.", ""), None, None))
    dist = HERE / "frontend" / "dist-static"
    for f in dist.rglob("*"):
        if f.is_file():
            rel = f.parent.relative_to(dist).as_posix()
            plan.append((f, f"{root}/app" + ("" if rel == "." else "/" + rel), None, None))
    for f in sorted([*data_dir.glob("*.json"), *data_dir.glob("*.bin")]):
        raw = f.read_bytes()
        plan.append((f, f"{root}/app/data", None, None))
        if len(raw) > 20_000:
            plan.append((f, f"{root}/app/data", gzip.compress(raw, 9), f.name + ".gz"))
    sent = 0
    cache: dict[str, dict] = {}
    import json as _json
    manifest = _json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    for f, rdir, blob, name in plan:
        rdir = rdir.replace("//", "/")
        if rdir not in cache:
            ensure(ftp, rdir)
            cache[rdir] = remote_sizes(ftp, rdir)
        if upload(ftp, f, rdir, cache[rdir], blob, name, manifest):
            sent += 1
            print("→", f"{rdir}/{name or f.name}")
            MANIFEST.write_text(_json.dumps(manifest, indent=1), encoding="utf-8")
    ftp.quit()
    print(f"залито файлів {sent} з {len(plan)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
