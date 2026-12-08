"""Сборка справочника PGN по полному логу, стандарту FMS и открытым источникам."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from pypdf import PdfReader

from scania_log import pgn_category, write_json


FMS_URL = "https://www.fms-standard.com/Bus/down_load/fms%20document_v_04_vers.13.10.2017.pdf"
FMS_GROUPS = {
    61443: "Электронное управление двигателем 2",
    61444: "Электронное управление двигателем 1",
    64777: "Накопительный расход топлива высокого разрешения",
    64893: "Контрольные индикаторы FMS",
    65102: "Двери и рампа автобуса",
    65131: "Моточасы на холостом ходу",
    65132: "Тахограф",
    65198: "Давление воздуха в тормозных контурах",
    65217: "Пробег высокого разрешения",
    65253: "Наработка двигателя",
    65257: "Накопительный расход топлива",
    65262: "Температуры двигателя",
    65265: "Круиз-контроль и скорость по колёсам",
    65266: "Часовой расход и топливная экономичность",
    65269: "Параметры окружающей среды",
    65276: "Уровни жидкостей",
}


def overview_rows(pdf: Path):
    """Извлекает строки сводной таблицы со страниц 59–60 PDF FMS.

    Для каждой строки сохраняет PGN, SPN, область применимости, номер страницы
    с подробным описанием и исходный текст строки.
    """
    result = []
    scope = "truck_and_bus"
    reader = PdfReader(pdf)
    for page_index in (58, 59):
        for line in reader.pages[page_index].extract_text().splitlines():
            if "Truck AND Bus Section" in line:
                scope = "truck_and_bus"
            elif "Truck only Section" in line:
                scope = "truck_only"
            elif "Bus only Section" in line:
                scope = "bus_only"
            match = re.match(r"^(\d{1,2})\s+(\d{4,6})\s+(.+)$", line.strip())
            if not match:
                continue
            definition_page, pgn, tail = match.groups()
            spn_match = re.match(r"^(\d+(?:\s*[-/]\s*\d+)*)\s+(.+)$", tail)
            spn = re.sub(r"\s+", "", spn_match.group(1)) if spn_match else None
            result.append({"pgn": int(pgn), "spn": spn, "scope": scope,
                           "definition_page": int(definition_page),
                           "overview_page": page_index + 1, "overview_row": line.strip()})
    return result


def build(root: Path):
    """Сопоставляет PGN полного лога с FMS и внешними источниками.

    Читает сводку кадров из profile.json, сверяет её с исходным ASC и объединяет
    статистику потоков по PGN. Записывает справочник и манифест в reference
    и возвращает список строк справочника.
    """
    output = root / "reference"
    output.mkdir(parents=True, exist_ok=True)
    pdf = root / "fms document_v_04_vers.13.10.2017.pdf"
    overview = overview_rows(pdf)
    assert len(overview) > 60, "Overview table extraction is incomplete"
    profile = json.loads((root / "output/profile.json").read_text(encoding="utf-8"))
    original = (root / profile["source"]).stat()
    if (profile["source_bytes"], profile["source_mtime_ns"]) != (original.st_size, original.st_mtime_ns):
        raise ValueError("Инвентаризация относится к другой версии ASC")
    full_counts = Counter()
    for message in profile["messages"]:
        full_counts[message["pgn_candidate"]] += message["count"]
    external = json.loads((output / "pgn_sources.json").read_text(encoding="utf-8"))
    streams = defaultdict(list)
    for message in profile["messages"]:
        streams[message["pgn_candidate"]].append(message)
    pgn_rows = []
    for pgn, count in full_counts.most_common():
        if pgn is None:
            continue
        matches = [row for row in overview if row["pgn"] == pgn]
        pages = sorted({row["definition_page"] for row in matches})
        scopes = sorted({row["scope"] for row in matches})
        details = external.get(str(pgn), {})
        if details:
            status = "published_definition"
        elif matches:
            status = "fms_bus_only" if scopes == ["bus_only"] else "fms"
        elif pgn_category(pgn) == "proprietary_range_candidate":
            status = "proprietary_range"
        else:
            status = "unidentified"
        source = details.get("url")
        if source is None and pages:
            source = FMS_URL + f"#page={pages[0]}"
        pgn_rows.append({
            "pgn": pgn, "pgn_hex": f"0x{pgn:05X}",
            "name_ru": details.get("name_ru") or FMS_GROUPS.get(pgn),
            "frames_full_log": count, "share_pct": 100 * count / profile["frame_count"],
            "can_ids": sorted({message["can_id_hex"] for message in streams[pgn]}),
            "source_addresses": sorted({message["source_address_candidate"] for message in streams[pgn]}),
            "definition_status": status, "source_url": source,
            "found_in_fms_overview": bool(matches), "fms_scope": ", ".join(scopes) or None,
            "fms_spns": ", ".join(sorted({row["spn"] for row in matches if row["spn"]})) or None,
            "fms_definition_pages": ", ".join(map(str, pages)) or None,
        })
    write_json(output / "pgn_reference.json", pgn_rows)
    manifest = {
        "fms_document": pdf.name, "fms_revision": "04 / 13.10.2017",
        "overview_pages": [59, 60],
        "pgn_reference_scope": "entire source ASC",
        "pgn_reference_frame_count": profile["frame_count"],
        "pgn_reference_rows": len(pgn_rows),
        "notes": [
            "PGN is a message group; SPN is an individual signal.",
            "Presence of PGN in the log does not prove availability of each SPN.",
            "Unknown PGNs are left unmapped; bus-only definitions are not silently applied to this truck.",
        ],
    }
    write_json(output / "manifest.json", manifest)
    print(f"Created {len(pgn_rows)} PGN reference rows -> {output}")
    return pgn_rows


if __name__ == "__main__":
    build(Path(__file__).resolve().parent)
