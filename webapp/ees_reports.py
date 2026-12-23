"""Звернення (баги й помилки) субдомену ees.yamayu.com.ua з архіву хостингу.

Форма «Повідомити про баг» (webapp/hosting/report-bug.php) шле в обробник головного домену
https://yamayu.com.ua/api/bug/report, а той кладе кожне звернення в каталог поза public_html:
    /bag/ees.yamayu.com.ua/<РРРР-ММ-ДД>/<РРРР-ММ-ДД_ГГХХСС_nНОМЕР>/     баг
    /errors/ees.yamayu.com.ua/<РРРР-ММ-ДД>/<...>/                       помилка
з файлами report.json, report.txt і files/. Опрацьоване позначається префіксом «✔ » в імені каталогу
і файлом done з датою.

    python ees_reports.py list                  нові (без ✔) звернення
    python ees_reports.py list --all            усі
    python ees_reports.py fetch <шлях> [папка]  скачати звернення з файлами
    python ees_reports.py done <шлях>           позначити опрацьованим

Доступ FTP береться з ~/.smartcity2026-hosting.env (FTP_HOST, FTP_USER, FTP_PASS).
"""
from __future__ import annotations

import io
import json
import os
import sys
from datetime import datetime
from ftplib import FTP_TLS, error_perm
from pathlib import Path

SITE = "ees.yamayu.com.ua"
BUCKETS = {"bag": "баг", "errors": "помилка"}
MARK = "✔ "


def connect() -> FTP_TLS:
    env = {}
    for line in Path.home().joinpath(".smartcity2026-hosting.env").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    f = FTP_TLS(env["FTP_HOST"], timeout=60, encoding="utf-8")
    f.login(env["FTP_USER"], env["FTP_PASS"])
    f.prot_p()
    return f


def ls(f: FTP_TLS, d: str):
    try:
        return [(n, fa) for n, fa in f.mlsd(d) if n not in (".", "..")]
    except error_perm:
        return []


def read(f: FTP_TLS, path: str) -> bytes:
    b = io.BytesIO()
    f.retrbinary(f"RETR {path}", b.write)
    return b.getvalue()


def cmd_list(f: FTP_TLS, show_all: bool):
    rows = []
    for bucket, label in BUCKETS.items():
        base = f"/{bucket}/{SITE}"
        for day, fa in sorted(ls(f, base)):
            if fa.get("type") != "dir":
                continue
            for name, fb in sorted(ls(f, f"{base}/{day}")):
                if fb.get("type") != "dir":
                    continue
                done = name.startswith(MARK)
                if done and not show_all:
                    continue
                path = f"{base}/{day}/{name}"
                try:
                    r = json.loads(read(f, f"{path}/report.json"))
                except Exception:
                    r = {}
                rows.append({"path": path, "kind": label, "done": done, "number": r.get("number"),
                             "subject": r.get("subject"), "page_url": r.get("page_url"), "contact": r.get("contact"),
                             "saved_at": r.get("saved_at"), "files": [x.get("name") for x in r.get("files", [])]})
    print(json.dumps(rows, ensure_ascii=False, indent=1))
    if not rows:
        print("Нових звернень немає" if not show_all else "Звернень немає", file=sys.stderr)


def cmd_fetch(f: FTP_TLS, path: str, out: Path):
    out.mkdir(parents=True, exist_ok=True)

    def pull(remote: str, local: Path):
        local.mkdir(parents=True, exist_ok=True)
        for n, fa in ls(f, remote):
            if fa.get("type") == "dir":
                pull(f"{remote}/{n}", local / n)
            else:
                (local / n).write_bytes(read(f, f"{remote}/{n}"))
    pull(path, out)
    print(f"Скачано в {out}")
    txt = out / "report.txt"
    if txt.exists():
        print(txt.read_text(encoding="utf-8"))


def cmd_done(f: FTP_TLS, path: str):
    parent, name = path.rsplit("/", 1)
    if name.startswith(MARK):
        print("Вже позначено")
        return
    stamp = datetime.now().strftime("%d.%m.%Y %H:%M")
    f.storbinary(f"STOR {path}/done", io.BytesIO(f"Опрацьовано {stamp}\n".encode("utf-8")))
    f.rename(path, f"{parent}/{MARK}{name}")
    print(f"Позначено: {parent}/{MARK}{name}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    if not a or a[0] not in ("list", "fetch", "done"):
        print(__doc__)
        sys.exit(1)
    f = connect()
    try:
        if a[0] == "list":
            cmd_list(f, "--all" in a)
        elif a[0] == "fetch":
            cmd_fetch(f, a[1], Path(a[2]) if len(a) > 2 else Path.cwd() / "reports" / a[1].rsplit("/", 1)[1].replace(MARK, ""))
        else:
            cmd_done(f, a[1])
    finally:
        f.quit()


if __name__ == "__main__":
    main()
