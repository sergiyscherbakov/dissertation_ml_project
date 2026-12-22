"""Читання датасетів будь-якого формату і будь-якої структури.

Кожен файл перетворюється на набір «частин» (parts). Частина буває
- table   таблиця pandas (CSV, аркуш Excel, таблиця SQL, вкладений JSON після розгортання);
- tree    вкладена структура (JSON, YAML, XML) для перегляду деревом;
- text    звичайний текст;
- binary  двійковий файл, для якого показується шістнадцятковий перегляд;
- image   зображення (у ZIP-архіві чи окремо).
Код із файлів ніколи не виконується, pickle не читається.
"""
from __future__ import annotations

import csv
import io
import json
import re
import sqlite3
import tempfile
import zipfile
import gzip
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MAX_ROWS = 200_000          # скільки рядків таблиці читати максимум
MAX_ARCHIVE_FILES = 200     # скільки файлів архіву розбирати
MAX_TEXT = 200_000          # скільки символів тексту показувати

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".svg"}


@dataclass
class Part:
    name: str
    kind: str                       # table | tree | text | binary | image
    source: str                     # файл, з якого отримано частину
    fmt: str                        # розпізнаний формат
    df: pd.DataFrame | None = None
    tree: Any = None
    text: str | None = None
    data: bytes | None = None
    note: str = ""
    meta: dict = field(default_factory=dict)


# ───────────────────────── допоміжне ─────────────────────────

def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1251", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _sniff_delimiter(sample: str) -> str | None:
    try:
        return csv.Sniffer().sniff(sample[:20000], delimiters=",;\t|").delimiter
    except csv.Error:
        lines = [l for l in sample.splitlines()[:20] if l.strip()]
        best, score = None, 0
        for d in [",", ";", "\t", "|"]:
            counts = [l.count(d) for l in lines]
            if counts and min(counts) > 0 and len(set(counts)) == 1 and counts[0] > score:
                best, score = d, counts[0]
        return best


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c) if str(c).strip() else f"col_{i}" for i, c in enumerate(df.columns)]
    # дублікати назв стовпців
    seen: dict[str, int] = {}
    cols = []
    for c in df.columns:
        if c in seen:
            seen[c] += 1
            cols.append(f"{c}.{seen[c]}")
        else:
            seen[c] = 0
            cols.append(c)
    df.columns = cols
    # спроба перетворити текстові стовпці на числа і дати
    for c in df.columns:
        if df[c].dtype == object:
            s = df[c]
            num = pd.to_numeric(s, errors="coerce")
            if s.notna().sum() and num.notna().sum() >= 0.95 * s.notna().sum():
                df[c] = num
                continue
            sample = s.dropna().astype(str).head(200)
            if len(sample) and sample.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.9:
                try:
                    df[c] = pd.to_datetime(s, errors="coerce")
                except Exception:
                    pass
    return df.head(MAX_ROWS)


def _json_to_parts(obj: Any, name: str, source: str, fmt: str) -> list[Part]:
    parts = [Part(name=name, kind="tree", source=source, fmt=fmt, tree=_trim_tree(obj),
                  note="Вкладена структура показана деревом")]
    for tname, records in _find_record_lists(obj, name):
        try:
            df = pd.json_normalize(records, max_level=3)
            if len(df.columns):
                parts.append(Part(name=tname, kind="table", source=source, fmt=fmt,
                                  df=_clean_df(df), note="Таблиця отримана розгортанням вкладених записів"))
        except Exception:
            continue
    return parts


def _find_record_lists(obj: Any, path: str, depth: int = 0) -> list[tuple[str, list]]:
    """Знаходить у вкладеній структурі списки однотипних записів (словників)."""
    found: list[tuple[str, list]] = []
    if depth > 6:
        return found
    if isinstance(obj, list):
        dicts = [x for x in obj if isinstance(x, dict)]
        if len(dicts) >= 1 and len(dicts) >= 0.8 * len(obj):
            found.append((path, dicts[:MAX_ROWS]))
        elif obj and all(not isinstance(x, (dict, list)) for x in obj[:100]):
            found.append((path, [{"value": x} for x in obj[:MAX_ROWS]]))
        elif obj and all(isinstance(x, list) for x in obj[:100]):
            found.append((path, [dict(enumerate(x)) for x in obj[:MAX_ROWS]]))
    elif isinstance(obj, dict):
        if obj and all(isinstance(v, list) for v in obj.values()) and \
                len({len(v) for v in obj.values()}) == 1 and \
                all(not isinstance(x, (dict, list)) for v in obj.values() for x in v[:50]):
            # словник стовпців {col: [..], col2: [..]}
            n = len(next(iter(obj.values())))
            found.append((path, [{k: v[i] for k, v in obj.items()} for i in range(min(n, MAX_ROWS))]))
            return found
        for k, v in obj.items():
            found += _find_record_lists(v, f"{path}.{k}", depth + 1)
    return found


def _trim_tree(obj: Any, depth: int = 0, budget: list | None = None) -> Any:
    """Обрізає дерево для передачі в інтерфейс (не більше ~3000 вузлів)."""
    if budget is None:
        budget = [3000]
    budget[0] -= 1
    if budget[0] < 0:
        return "…"
    if isinstance(obj, dict):
        out = {}
        for i, (k, v) in enumerate(obj.items()):
            if i >= 100:
                out["…"] = f"ще {len(obj) - 100} ключів"
                break
            out[str(k)] = _trim_tree(v, depth + 1, budget)
        return out
    if isinstance(obj, list):
        out = [_trim_tree(v, depth + 1, budget) for v in obj[:30]]
        if len(obj) > 30:
            out.append(f"… ще {len(obj) - 30} елементів")
        return out
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, bytes):
        return f"<{len(obj)} байт>"
    if isinstance(obj, str) and len(obj) > 500:
        return obj[:500] + "…"
    return obj


def _xml_to_obj(elem) -> Any:
    d: dict[str, Any] = {}
    if elem.attrib:
        d.update({f"@{k}": v for k, v in elem.attrib.items()})
    children = list(elem)
    if children:
        groups: dict[str, list] = {}
        for ch in children:
            tag = re.sub(r"^\{.*?\}", "", ch.tag)
            groups.setdefault(tag, []).append(_xml_to_obj(ch))
        for tag, items in groups.items():
            d[tag] = items if len(items) > 1 else items[0]
    text = (elem.text or "").strip()
    if text:
        if d:
            d["#text"] = text
        else:
            return text
    return d


# ───────────────────────── SQL-дамп ─────────────────────────

def _sql_dump_to_parts(text: str, source: str) -> list[Part]:
    """Розбирає SQL-дамп (MySQL, PostgreSQL, SQLite) у таблиці без виконання на сервері.

    Спершу пробує sqlite3 після спрощення синтаксису, далі власний розбір INSERT.
    """
    tables_cols: dict[str, list[str]] = {}
    for m in re.finditer(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[`\"\[]?([\w.]+)[`\"\]]?\s*\((.*?)\)\s*(?:ENGINE|;|\)|WITH|TABLESPACE)",
                         text, re.S | re.I):
        tname = m.group(1).split(".")[-1]
        cols = []
        for line in re.split(r",\s*\n", m.group(2)):
            line = line.strip()
            cm = re.match(r"[`\"\[]?(\w+)[`\"\]]?\s+\w+", line)
            if cm and not re.match(r"(PRIMARY|UNIQUE|KEY|INDEX|CONSTRAINT|FOREIGN|CHECK|FULLTEXT)\b", line, re.I):
                cols.append(cm.group(1))
        tables_cols[tname] = cols

    rows: dict[str, list[list]] = {}
    ins_cols: dict[str, list[str]] = {}
    for m in re.finditer(r"INSERT\s+(?:IGNORE\s+)?INTO\s+[`\"\[]?([\w.]+)[`\"\]]?\s*(\(([^)]*)\))?\s*VALUES\s*(.*?);\s*(?=\n|$)",
                         text, re.S | re.I):
        tname = m.group(1).split(".")[-1]
        if m.group(3):
            ins_cols[tname] = [c.strip(" `\"[]") for c in m.group(3).split(",")]
        for tup in _split_values(m.group(4)):
            rows.setdefault(tname, []).append(tup)
            if len(rows[tname]) >= MAX_ROWS:
                break

    parts: list[Part] = []
    names = list(dict.fromkeys(list(tables_cols) + list(rows)))
    for t in names:
        cols = ins_cols.get(t) or tables_cols.get(t) or []
        data = rows.get(t, [])
        width = max([len(r) for r in data] + [len(cols)]) if (data or cols) else 0
        cols = cols + [f"col_{i}" for i in range(len(cols), width)]
        df = pd.DataFrame([r + [None] * (width - len(r)) for r in data], columns=cols[:width]) if width else pd.DataFrame()
        parts.append(Part(name=t, kind="table", source=source, fmt="SQL-дамп", df=_clean_df(df),
                          note=f"Таблиця з дампу SQL, стовпців {len(cols)}, рядків {len(df)}",
                          meta={"schema_columns": tables_cols.get(t, [])}))
    if not parts:
        parts.append(Part(name=Path(source).stem, kind="text", source=source, fmt="SQL", text=text[:MAX_TEXT],
                          note="У файлі SQL не знайдено таблиць і вставок даних"))
    return parts


def _split_values(s: str) -> list[list]:
    """Розбирає (..),(..) у список кортежів з урахуванням лапок і екранування."""
    out, cur, field_buf = [], None, []
    i, n = 0, len(s)
    in_str, quote = False, ""
    depth = 0
    while i < n:
        ch = s[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                nxt = s[i + 1]
                field_buf.append({"n": "\n", "t": "\t", "r": "\r", "0": ""}.get(nxt, nxt))
                i += 2
                continue
            if ch == quote:
                if i + 1 < n and s[i + 1] == quote:
                    field_buf.append(quote)
                    i += 2
                    continue
                in_str = False
                i += 1
                continue
            field_buf.append(ch)
        else:
            if ch in ("'", '"'):
                in_str, quote = True, ch
                field_buf.append("\x00STR")
            elif ch == "(":
                depth += 1
                if depth == 1:
                    cur, field_buf = [], []
                else:
                    field_buf.append(ch)
            elif ch == ")":
                depth -= 1
                if depth == 0 and cur is not None:
                    cur.append(_sql_value(field_buf))
                    out.append(cur)
                    cur = None
                else:
                    field_buf.append(ch)
            elif ch == "," and depth == 1:
                cur.append(_sql_value(field_buf))
                field_buf = []
            elif depth >= 1:
                field_buf.append(ch)
        i += 1
    return out


def _sql_value(buf: list[str]):
    if buf and buf[0] == "\x00STR":
        return "".join(buf[1:])
    v = "".join(buf).strip()
    if v.upper() == "NULL" or v == "":
        return None
    if v.upper() in ("TRUE", "FALSE"):
        return v.upper() == "TRUE"
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


# ───────────────────────── головний розбір ─────────────────────────

def read_any(name: str, raw: bytes, depth: int = 0) -> list[Part]:
    ext = Path(name).suffix.lower()
    stem = Path(name).stem
    try:
        return _read(name, ext, stem, raw, depth)
    except Exception as e:  # файл пошкоджений або формат не той, що заявлено розширенням
        parts = _fallback(name, raw)
        for p in parts:
            p.note = f"Не вдалося прочитати як {ext or 'відомий формат'} ({type(e).__name__}: {e}). " + p.note
        return parts


def _read(name: str, ext: str, stem: str, raw: bytes, depth: int) -> list[Part]:
    # архіви
    if ext == ".zip" or raw[:4] == b"PK\x03\x04" and ext not in (".xlsx", ".xlsm", ".docx", ".ods"):
        return _read_zip(name, raw, depth)
    if ext in (".gz", ".gzip") and not name.lower().endswith(".tar.gz"):
        inner = Path(name).with_suffix("").name
        return read_any(inner, gzip.decompress(raw), depth + 1)
    if ext in (".tar", ".tgz") or name.lower().endswith(".tar.gz"):
        return _read_tar(name, raw, depth)

    if ext in (".csv", ".tsv", ".tab", ".txt", ".dat", ".data", ".psv"):
        text = _decode(raw)
        sep = "\t" if ext in (".tsv", ".tab") else ("|" if ext == ".psv" else _sniff_delimiter(text))
        if sep is None:
            return [Part(name=stem, kind="text", source=name, fmt="Текст", text=text[:MAX_TEXT],
                         note="Роздільника стовпців не знайдено, файл показано як текст",
                         meta={"lines": text.count("\n") + 1})]
        df = pd.read_csv(io.StringIO(text), sep=sep, nrows=MAX_ROWS, engine="python", on_bad_lines="skip")
        label = {"\t": "TSV", ",": "CSV", ";": "CSV (;)", "|": "PSV"}.get(sep, "CSV")
        return [Part(name=stem, kind="table", source=name, fmt=label, df=_clean_df(df),
                     note=f"Роздільник «{repr(sep)[1:-1]}»")]

    if ext in (".xlsx", ".xlsm", ".xls", ".ods"):
        engine = {".xls": "xlrd", ".ods": "odf"}.get(ext)
        sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None, nrows=MAX_ROWS, engine=engine)
        fmt = {".xls": "Excel 97-2003", ".ods": "OpenDocument"}.get(ext, "Excel")
        return [Part(name=f"{stem} / {sh}", kind="table", source=name, fmt=fmt, df=_clean_df(df),
                     note=f"Аркуш «{sh}»") for sh, df in sheets.items()]

    if ext in (".json", ".geojson"):
        text = _decode(raw)
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            lines = [json.loads(l) for l in text.splitlines() if l.strip()]
            return _json_to_parts(lines, stem, name, "JSON Lines")
        return _json_to_parts(obj, stem, name, "JSON")

    if ext in (".jsonl", ".ndjson"):
        lines = [json.loads(l) for l in _decode(raw).splitlines()[:MAX_ROWS] if l.strip()]
        return _json_to_parts(lines, stem, name, "JSON Lines")

    if ext in (".yaml", ".yml"):
        import yaml
        obj = yaml.safe_load(_decode(raw))
        return _json_to_parts(obj, stem, name, "YAML")

    if ext == ".xml":
        import xml.etree.ElementTree as ET
        root = ET.fromstring(raw)
        obj = {re.sub(r"^\{.*?\}", "", root.tag): _xml_to_obj(root)}
        parts = _json_to_parts(obj, stem, name, "XML")
        try:
            df = pd.read_xml(io.BytesIO(raw))
            parts.append(Part(name=f"{stem} (рядки)", kind="table", source=name, fmt="XML", df=_clean_df(df),
                              note="Таблиця з повторюваних елементів XML"))
        except Exception:
            pass
        return parts

    if ext in (".html", ".htm"):
        tables = pd.read_html(io.StringIO(_decode(raw)))
        return [Part(name=f"{stem} / таблиця {i + 1}", kind="table", source=name, fmt="HTML", df=_clean_df(t))
                for i, t in enumerate(tables)]

    if ext == ".parquet":
        return [Part(name=stem, kind="table", source=name, fmt="Parquet", df=_clean_df(pd.read_parquet(io.BytesIO(raw))))]
    if ext == ".feather":
        return [Part(name=stem, kind="table", source=name, fmt="Feather", df=_clean_df(pd.read_feather(io.BytesIO(raw))))]
    if ext == ".orc":
        return [Part(name=stem, kind="table", source=name, fmt="ORC", df=_clean_df(pd.read_orc(io.BytesIO(raw))))]

    if ext == ".sql":
        return _sql_dump_to_parts(_decode(raw), name)

    if ext in (".db", ".sqlite", ".sqlite3") or raw[:16] == b"SQLite format 3\x00":
        return _read_sqlite(name, raw)

    if ext == ".npy":
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        return [_array_part(stem, name, arr, "NumPy")]
    if ext == ".npz":
        z = np.load(io.BytesIO(raw), allow_pickle=False)
        return [_array_part(f"{stem} / {k}", name, z[k], "NumPy NPZ") for k in z.files]

    if ext in (".sav", ".zsav", ".dta", ".sas7bdat", ".xpt"):
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
            f.write(raw)
            p = f.name
        if ext == ".dta":
            df = pd.read_stata(p)
        elif ext in (".sas7bdat", ".xpt"):
            df = pd.read_sas(p)
        else:
            df = pd.read_spss(p)
        return [Part(name=stem, kind="table", source=name, fmt=ext[1:].upper(), df=_clean_df(df))]

    if ext in (".pkl", ".pickle", ".joblib"):
        return [Part(name=stem, kind="binary", source=name, fmt="Pickle", data=raw[:4096],
                     note="Файли pickle не відкриваються, бо під час читання можуть виконати сторонній код. "
                          "Збережіть дані у CSV, Parquet або JSON")]

    if ext in IMAGE_EXT:
        return [Part(name=stem, kind="image", source=name, fmt=ext[1:].upper(), data=raw)]

    return _fallback(name, raw)


def _fallback(name: str, raw: bytes) -> list[Part]:
    stem = Path(name).stem
    sample = raw[:4096]
    if sample and sum(b < 9 or 13 < b < 32 for b in sample) / len(sample) < 0.05:
        text = _decode(raw)
        stripped = text.lstrip()
        if stripped[:1] in "[{":
            try:
                return _json_to_parts(json.loads(text), stem, name, "JSON")
            except Exception:
                pass
        if re.search(r"\b(CREATE\s+TABLE|INSERT\s+INTO)\b", text[:200000], re.I):
            return _sql_dump_to_parts(text, name)
        sep = _sniff_delimiter(text)
        if sep:
            try:
                df = pd.read_csv(io.StringIO(text), sep=sep, nrows=MAX_ROWS, engine="python", on_bad_lines="skip")
                if df.shape[1] > 1:
                    return [Part(name=stem, kind="table", source=name, fmt="Розділений текст", df=_clean_df(df))]
            except Exception:
                pass
        return [Part(name=stem, kind="text", source=name, fmt="Текст", text=text[:MAX_TEXT],
                     meta={"lines": text.count("\n") + 1})]
    return [Part(name=stem, kind="binary", source=name, fmt="Двійковий", data=raw[:4096],
                 note=f"Формат не розпізнано, показано перші {min(len(raw), 4096)} байт")]


def _array_part(name: str, source: str, arr: np.ndarray, fmt: str) -> Part:
    if arr.ndim == 1:
        df = pd.DataFrame({"value": arr})
    elif arr.ndim == 2:
        df = pd.DataFrame(arr, columns=[f"x{i}" for i in range(arr.shape[1])])
    else:
        df = pd.DataFrame(arr.reshape(arr.shape[0], -1))
        df.columns = [f"x{i}" for i in range(df.shape[1])]
    return Part(name=name, kind="table", source=source, fmt=fmt, df=_clean_df(df),
                note=f"Масив форми {tuple(arr.shape)}, тип {arr.dtype}")


def _read_sqlite(name: str, raw: bytes) -> list[Part]:
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        f.write(raw)
        p = f.name
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%'")]
        return [Part(name=t, kind="table", source=name, fmt="SQLite",
                     df=_clean_df(pd.read_sql_query(f'SELECT * FROM "{t}" LIMIT {MAX_ROWS}', con))) for t in tables]
    finally:
        con.close()


def _read_zip(name: str, raw: bytes, depth: int) -> list[Part]:
    parts: list[Part] = []
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        infos = [i for i in z.infolist() if not i.is_dir() and not i.filename.startswith("__MACOSX")
                 and not Path(i.filename).name.startswith(".")]
        if depth > 2:
            return [Part(name=Path(name).stem, kind="text", source=name, fmt="ZIP",
                         text="\n".join(i.filename for i in infos), note="Вкладеність архівів понад 3 рівні")]
        for info in infos[:MAX_ARCHIVE_FILES]:
            for p in read_any(info.filename, z.read(info), depth + 1):
                p.source = f"{name} › {p.source}"
                parts.append(p)
        if len(infos) > MAX_ARCHIVE_FILES:
            parts.append(Part(name="інші файли", kind="text", source=name, fmt="ZIP",
                              text="\n".join(i.filename for i in infos[MAX_ARCHIVE_FILES:]),
                              note=f"Розібрано перші {MAX_ARCHIVE_FILES} файлів"))
    return parts


def _read_tar(name: str, raw: bytes, depth: int) -> list[Part]:
    parts: list[Part] = []
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as t:
        members = [m for m in t.getmembers() if m.isfile()][:MAX_ARCHIVE_FILES]
        for m in members:
            f = t.extractfile(m)
            if f is None:
                continue
            for p in read_any(m.name, f.read(), depth + 1):
                p.source = f"{name} › {p.source}"
                parts.append(p)
    return parts
