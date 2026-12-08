"""Чтение ASC-записей Scania, инвентаризация CAN-кадров и экспорт в Parquet.

Время в файле задано в секундах внутри участка записи. Из расширенных
CAN ID извлекаются кандидаты на поля J1939.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from itertools import islice
import json
from pathlib import Path
import sys
import time


@dataclass(slots=True)
class Frame:
    """CAN-кадр в порядке записи с исходным номером строки и временем внутри участка."""
    index: int
    line: int
    segment: int
    timestamp_us: int
    channel: int
    can_id: int
    extended: bool
    direction: str
    data: bytes


def timestamp_us(text: str) -> int:
    """Переводит строку с секундами в целые микросекунды без округления.

    Принимает неотрицательное число с одной–шестью цифрами после точки.
    При неверном формате возбуждает ValueError.
    """
    whole, dot, fraction = text.partition(".")
    if not whole.isdigit() or not dot or not fraction.isdigit() or len(fraction) > 6:
        raise ValueError(f"Expected nonnegative seconds with 1-6 decimal places: {text!r}")
    return int(whole) * 1_000_000 + int(fraction.ljust(6, "0"))


def read_frames(path: Path, headers: list | None = None):
    """Построчно читает ASC и выдаёт объекты Frame в исходном порядке.

    Новый участок начинается при уменьшении времени или новом заголовке date.
    Если передан список headers, добавляет в него заголовки date и base.
    При ошибке формата сообщает номер строки исходного файла.
    """
    previous = None
    index = 0
    segment = 0
    new_recording = False
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields or fields[0].startswith("//"):
                continue
            if fields[0] == "date":
                if headers is not None:
                    headers.append({"line": line_number, "text": line.strip()})
                new_recording = index > 0
                continue
            if fields[0] == "base":
                if fields != ["base", "hex", "timestamps", "absolute"]:
                    raise ValueError(f"Line {line_number}: unsupported header {line.strip()!r}")
                if headers is not None:
                    headers.append({"line": line_number, "text": line.strip()})
                continue
            if fields == ["no", "internal", "events", "logged"]:
                continue
            try:
                if len(fields) < 6 or fields[3] not in ("Rx", "Tx") or fields[4] != "d":
                    raise ValueError("unsupported record (only classic CAN data frames are supported)")
                stamp = timestamp_us(fields[0])
                channel = int(fields[1])
                extended = fields[2].lower().endswith("x")
                id_text = fields[2][:-1] if extended else fields[2]
                can_id = int(id_text, 16)
                if not 0 <= can_id <= (0x1FFFFFFF if extended else 0x7FF):
                    raise ValueError("CAN ID is outside its format's range")
                dlc = int(fields[5])
                if channel < 1 or not 0 <= dlc <= 8:
                    raise ValueError("invalid ASC channel or classic CAN DLC")
                if len(fields) != 6 + dlc or any(len(token) != 2 for token in fields[6:]):
                    raise ValueError("payload token count/width does not match DLC")
                data = bytes.fromhex(" ".join(fields[6:]))
            except ValueError as error:
                raise ValueError(f"Line {line_number}: {error}; {line.strip()[:160]}") from error
            if index and (new_recording or stamp < previous):
                segment += 1
            new_recording = False
            previous = stamp
            yield Frame(index, line_number, segment, stamp, channel, can_id,
                        extended, fields[3], data)
            index += 1


def j1939_fields(can_id: int, extended: bool = True) -> tuple:
    """Извлекает из расширенного CAN ID PGN, приоритет, адрес отправителя и адрес назначения.

    Для PDU1 отделяет адрес назначения от PGN. Для PDU2 адрес назначения
    равен None. Для стандартного CAN ID возвращает четыре None.
    """
    if not extended:
        return None, None, None, None
    pf = (can_id >> 16) & 0xFF
    pgn = (can_id >> 8) & 0x3FFFF
    destination = None
    if pf < 240:
        pgn &= 0x3FF00
        destination = (can_id >> 8) & 0xFF
    return pgn, (can_id >> 26) & 7, can_id & 0xFF, destination


@dataclass(frozen=True, slots=True)
class Signal:
    """Описание сигнала FMS с расположением в кадре, масштабом и единицей измерения."""
    pgn: int
    spn: int
    name: str
    label: str
    unit: str
    byte_start: int  # Индекс байта с нуля. В FMS нумерация начинается с единицы.
    byte_count: int
    scale: float
    offset: float
    pdf_page: int


# Источник определений — FMS v04 от 13.10.2017. Страницы указаны в строках.
# В список включены стандартные числовые сигналы из одиночных кадров.
SIGNALS = (
    Signal(61444, 190, "engine_speed_rpm", "Обороты двигателя", "rpm", 3, 2, 0.125, 0, 11),
    Signal(65265, 84, "wheel_speed_kmh", "Скорость по колёсам", "km/h", 1, 2, 1 / 256, 0, 35),
    Signal(65266, 183, "fuel_rate_lph", "Часовой расход топлива", "L/h", 0, 2, 0.05, 0, 22),
    Signal(65262, 110, "coolant_temperature_c", "Температура охлаждающей жидкости", "degC", 0, 1, 1, -40, 19),
)
SIGNALS_BY_PGN = {signal.pgn: signal for signal in SIGNALS}
PGN_NAMES = {
    61444: "EEC1 — Electronic Engine Controller 1",
    65265: "CCVS1 — Cruise Control / Vehicle Speed 1",
    65266: "LFE — Fuel Economy",
    65262: "ET1 — Engine Temperature 1",
    60160: "TP.DT — Transport Protocol Data Transfer",
    60416: "TP.CM — Transport Protocol Connection Management",
}


def decode_signal(pgn: int | None, data: bytes):
    """Расшифровывает базовый сигнал FMS из полезной нагрузки кадра.

    Для известного PGN возвращает описание сигнала, сырое число, физическое
    значение и признак качества. Значение отсутствует при коротком кадре
    или служебном коде. Для PGN без определения возвращает None.
    """
    definition = SIGNALS_BY_PGN.get(pgn)
    if definition is None:
        return None
    start = definition.byte_start
    end = start + definition.byte_count
    if len(data) < end:
        return definition, None, None, "short_payload"
    raw = int.from_bytes(data[start:end], "little")
    high = raw >> (8 * (definition.byte_count - 1))
    # Служебные коды J1939 определяются по старшему байту числового поля.
    # Для кодов FB–FD сохраняем сырое число и отдельно указываем статус.
    if high == 0xFF:
        return definition, raw, None, "not_available"
    if high == 0xFE:
        return definition, raw, None, "error"
    if high >= 0xFB:
        return definition, raw, None, "reserved_or_parameter_specific"
    return definition, raw, raw * definition.scale + definition.offset, "valid"


def _frame_record(frame: Frame) -> dict:
    """Готовит строку таблицы кадров из объекта Frame.

    Сохраняет исходные байты, добавляет время в секундах, CAN ID в hex и поля
    J1939. Для отсутствующих байтов короткого кадра записывает None.
    """
    pgn, priority, source_address, destination = j1939_fields(frame.can_id, frame.extended)
    return {
        "frame_index": frame.index, "source_line": frame.line, "segment_id": frame.segment,
        "timestamp_us": frame.timestamp_us, "time_s": frame.timestamp_us / 1_000_000,
        "channel": frame.channel, "can_id": frame.can_id, "can_id_hex": f"{frame.can_id:08X}",
        "is_extended": frame.extended, "direction": frame.direction, "dlc": len(frame.data),
        "data": frame.data,
        **{f"byte_{i}": frame.data[i] if i < len(frame.data) else None for i in range(8)},
        "pgn_candidate": pgn, "priority_candidate": priority,
        "source_address_candidate": source_address, "destination_address_candidate": destination,
    }


def _signal_record(frame: Frame, pgn: int | None, source_address: int | None) -> dict | None:
    """Готовит строку сигнала с привязкой к кадру, источником и признаком качества.

    Возвращает None для PGN без определения в базовом декодере.
    """
    decoded = decode_signal(pgn, frame.data)
    if decoded is None:
        return None
    definition, raw, value, quality = decoded
    return {
        "frame_index": frame.index, "segment_id": frame.segment,
        "timestamp_us": frame.timestamp_us, "channel": frame.channel,
        "source_address_candidate": source_address, "pgn": pgn, "spn": definition.spn,
        "signal": definition.name, "unit": definition.unit, "raw_value": raw,
        "value": value, "quality": quality, "definition_pdf_page": definition.pdf_page,
    }


def load_sample(source: Path, limit: int):
    """Читает из ASC не более limit кадров и собирает выборку в памяти.

    Возвращает таблицу кадров, таблицу сигналов и список заголовков ASC.
    Даже у пустой таблицы сигналов остаются имена столбцов.
    """
    import pandas as pd

    if limit <= 0:
        raise ValueError("Размер выборки должен быть положительным")

    headers = []
    frames, signals = [], []
    with closing(read_frames(source, headers)) as reader:
        for frame in islice(reader, limit):
            record = _frame_record(frame)
            frames.append(record)
            signal = _signal_record(frame, record["pgn_candidate"], record["source_address_candidate"])
            if signal is not None:
                signals.append(signal)
    if not frames:
        raise ValueError("В ASC не найдено кадров данных")

    frames_df = pd.DataFrame.from_records(frames)
    frames_df.insert(frames_df.columns.get_loc("data") + 1, "data_hex",
                     frames_df["data"].map(lambda payload: payload.hex(" ").upper()))
    nullable_ints = [*[f"byte_{i}" for i in range(8)], "pgn_candidate", "priority_candidate",
                     "source_address_candidate", "destination_address_candidate"]
    frames_df[nullable_ints] = frames_df[nullable_ints].astype("Int64")

    # Явный список столбцов сохраняет структуру даже у пустой таблицы сигналов.
    signal_columns = [
        "frame_index", "segment_id", "timestamp_us", "channel", "source_address_candidate",
        "pgn", "spn", "signal", "raw_value", "value", "unit", "quality",
    ]
    signals_df = pd.DataFrame.from_records(signals, columns=signal_columns)
    signals_df.insert(2, "time_s", signals_df.pop("timestamp_us").astype("int64") / 1_000_000)
    return frames_df, signals_df, headers


def describe_frame_columns(frames, catalog: Path):
    """Сопоставляет столбцы таблицы кадров с их типами и описаниями из JSON.

    Сохраняет строки для всех столбцов переданной таблицы, включая столбцы
    без описания в справочнике.
    """
    import pandas as pd

    descriptions = json.loads(catalog.read_text(encoding="utf-8"))
    schema = frames.dtypes.rename("Тип").rename_axis("Столбец").astype(str).reset_index()
    return schema.merge(pd.DataFrame(descriptions), on="Столбец", how="left", validate="one_to_one")


def pgn_category(pgn: int | None) -> str:
    """Классифицирует PGN по номеру.

    Выделяет сообщения транспорта J1939, кандидаты из проприетарных
    диапазонов, другие кандидаты PGN и кадры со стандартным CAN ID.
    """
    if pgn is None:
        return "standard_can_id"
    if pgn in (60160, 60416):
        return "transport_protocol"
    if pgn == 61184 or 65280 <= pgn <= 65535:
        return "proprietary_range_candidate"
    return "other_pgn_candidate"


@dataclass(slots=True)
class MessageStats:
    """Накопительная статистика одного потока с интервалами внутри участка."""
    count: int = 0
    all_ff: int = 0
    first_data_hex: str = ""
    last_segment: int = -1
    last_time_us: int = 0
    interval_count: int = 0
    interval_sum_us: int = 0
    interval_min_us: int | None = None
    interval_max_us: int | None = None

    def add(self, frame: Frame):
        """Учитывает очередной кадр в статистике потока.

        Запоминает первый набор байтов, считает кадры с заполнением FF и обновляет
        сумму и крайние значения интервалов между кадрами одного участка.
        """
        self.count += 1
        if self.count == 1:
            self.first_data_hex = frame.data.hex(" ")
        self.all_ff += bool(frame.data) and frame.data == b"\xff" * len(frame.data)
        if self.last_segment == frame.segment:
            interval = frame.timestamp_us - self.last_time_us
            self.interval_count += 1
            self.interval_sum_us += interval
            self.interval_min_us = interval if self.interval_min_us is None else min(self.interval_min_us, interval)
            self.interval_max_us = interval if self.interval_max_us is None else max(self.interval_max_us, interval)
        self.last_segment = frame.segment
        self.last_time_us = frame.timestamp_us


def write_json(path: Path, value):
    """Записывает данные как читаемый UTF-8 JSON через временный файл.

    Заменяет целевой файл после того, как запись временного файла завершена.
    """
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def profile(source: Path, output: Path):
    """Собирает статистику по всему ASC и записывает её в profile.json.

    За один проход считает кадры, участки и потоки, измеряет интервалы внутри
    участков и собирает статистику качества и значений базовых сигналов.
    Возвращает словарь сводки. Размер и время изменения ASC проверяются
    до и после чтения.
    """
    started = time.monotonic()
    original_stat = source.stat()
    headers = []
    messages = {}
    decoded_stats = {}
    segments = []
    channels, directions, dlcs, formats = Counter(), Counter(), Counter(), Counter()
    total = 0
    for frame in read_frames(source, headers):
        total += 1
        channels[frame.channel] += 1
        directions[frame.direction] += 1
        dlcs[len(frame.data)] += 1
        formats["extended" if frame.extended else "standard"] += 1
        key = (frame.channel, frame.can_id, frame.extended, frame.direction)
        stats = messages.get(key)
        if stats is None:
            stats = messages[key] = MessageStats()
        stats.add(frame)
        if frame.segment == len(segments):
            segments.append({"segment_id": frame.segment, "first_frame_index": frame.index,
                             "first_source_line": frame.line, "frame_count": 0,
                             "first_time_us": frame.timestamp_us, "last_time_us": frame.timestamp_us})
        segment = segments[-1]
        segment["frame_count"] += 1
        segment["last_time_us"] = frame.timestamp_us
        pgn, _, source_address, _ = j1939_fields(frame.can_id, frame.extended)
        decoded = decode_signal(pgn, frame.data)
        if decoded is not None:
            definition, _, value, quality = decoded
            signal_key = (frame.channel, source_address, definition.name)
            signal_stats = decoded_stats.setdefault(signal_key, {
                "name": definition.name, "label": definition.label, "unit": definition.unit,
                "pgn": pgn, "spn": definition.spn, "channel": frame.channel,
                "source_address": source_address, "definition_pdf_page": definition.pdf_page,
                "count": 0, "quality_counts": Counter(), "min": None, "max": None, "sum": 0.0,
            })
            signal_stats["count"] += 1
            signal_stats["quality_counts"][quality] += 1
            if value is not None:
                signal_stats["sum"] += value
                signal_stats["min"] = value if signal_stats["min"] is None else min(signal_stats["min"], value)
                signal_stats["max"] = value if signal_stats["max"] is None else max(signal_stats["max"], value)
        if total % 1_000_000 == 0:
            print(f"Profiled {total:,} frames ({time.monotonic() - started:.0f}s)", file=sys.stderr, flush=True)
    final_stat = source.stat()
    if (original_stat.st_size, original_stat.st_mtime_ns) != (final_stat.st_size, final_stat.st_mtime_ns):
        raise ValueError("Source file changed during the scan")
    if not total:
        raise ValueError("No supported CAN data frames found")
    inventory = []
    for (channel, can_id, extended, direction), stats in messages.items():
        pgn, priority, source_address, destination = j1939_fields(can_id, extended)
        inventory.append({
            "channel": channel, "can_id_hex": f"{can_id:08X}", "is_extended": extended,
            "direction": direction, "count": stats.count, "share_pct": 100 * stats.count / total,
            "pgn_candidate": pgn, "pgn_hex": None if pgn is None else f"{pgn:05X}",
            "pgn_name": PGN_NAMES.get(pgn), "category": pgn_category(pgn),
            "priority_candidate": priority, "source_address_candidate": source_address,
            "destination_address_candidate": destination, "first_data_hex": stats.first_data_hex,
            "all_ff_payload_count": stats.all_ff,
            "interval_count": stats.interval_count,
            "mean_interval_ms": stats.interval_sum_us / stats.interval_count / 1000 if stats.interval_count else None,
            "min_interval_ms": stats.interval_min_us / 1000 if stats.interval_min_us is not None else None,
            "max_interval_ms": stats.interval_max_us / 1000 if stats.interval_max_us is not None else None,
        })
    inventory.sort(key=lambda row: (-row["count"], row["can_id_hex"]))
    for segment in segments:
        segment["span_s"] = (segment["last_time_us"] - segment["first_time_us"]) / 1_000_000
    signals = []
    for signal_stats in decoded_stats.values():
        valid = signal_stats["quality_counts"]["valid"]
        signal_stats["mean"] = signal_stats.pop("sum") / valid if valid else None
        signal_stats["valid_pct"] = 100 * valid / signal_stats["count"]
        signals.append(signal_stats)
    summary = {
        "source": source.name, "source_bytes": original_stat.st_size,
        "source_mtime_ns": original_stat.st_mtime_ns, "frame_count": total,
        "unique_can_ids": len({(key[1], key[2]) for key in messages}),
        "message_stream_count": len(messages),
        "unique_pgn_candidates": len({row["pgn_candidate"] for row in inventory if row["pgn_candidate"] is not None}),
        "channels": channels, "directions": directions, "payload_lengths": dlcs,
        "id_formats": formats, "segment_count": len(segments),
        "sum_segment_spans_s": sum(segment["span_s"] for segment in segments),
        "headers": headers, "segments": segments, "messages": inventory,
        "signals": signals, "elapsed_s": time.monotonic() - started,
        "notes": [
            "Source order and ASC channel numbers (one-based) are preserved.",
            "Segments mark time regressions/new date headers, not confirmed trips.",
            "Sum of segment spans is not confirmed continuous recording duration; gaps are unknown.",
            "J1939 fields are candidates computed for extended IDs; unmapped does not mean proprietary.",
            "Four numeric single-frame FMS signals are decoded; no TP reassembly or vendor-specific definitions.",
            "Numeric FB-FD high bytes are retained as reserved/parameter-specific; FE as error; FF as unavailable.",
            "Signal means are per-frame means of valid values, not time-weighted means.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "profile.json", summary)
    print(f"Profile: {total:,} frames, {len(segments)} segments -> {output / 'profile.json'}", flush=True)
    return summary


def export(source: Path, output: Path, limit: int | None, batch_size: int = 50_000):
    """Выгружает первые limit кадров ASC или весь файл при limit=None.

    В папке output создаёт таблицы кадров и сигналов в Parquet и манифест
    с количеством строк и сведениями об исходном ASC. Кадры обрабатываются
    пакетами по batch_size строк, чтобы ограничить расход памяти.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    original_stat = source.stat()
    frame_schema = pa.schema([
        ("frame_index", pa.int64()), ("source_line", pa.int64()), ("segment_id", pa.int32()),
        ("timestamp_us", pa.int64()), ("time_s", pa.float64()), ("channel", pa.int16()),
        ("can_id", pa.uint32()), ("can_id_hex", pa.string()), ("is_extended", pa.bool_()),
        ("direction", pa.string()), ("dlc", pa.uint8()), ("data", pa.binary()),
        *[(f"byte_{i}", pa.uint8()) for i in range(8)],
        ("pgn_candidate", pa.uint32()), ("priority_candidate", pa.uint8()),
        ("source_address_candidate", pa.uint8()), ("destination_address_candidate", pa.uint8()),
    ], metadata={b"source": source.name.encode("utf-8"), b"time_unit": b"microseconds within segment"})
    signal_schema = pa.schema([
        ("frame_index", pa.int64()), ("segment_id", pa.int32()), ("timestamp_us", pa.int64()),
        ("channel", pa.int16()), ("source_address_candidate", pa.uint8()),
        ("pgn", pa.uint32()), ("spn", pa.uint32()), ("signal", pa.string()),
        ("unit", pa.string()), ("raw_value", pa.uint32()), ("value", pa.float64()),
        ("quality", pa.string()), ("definition_pdf_page", pa.int16()),
    ], metadata={b"definitions": b"FMS-Standard v04 2017-10-13; four numeric signals only"})
    output.mkdir(parents=True, exist_ok=True)
    frames, signals = [], []
    count = signal_count = 0
    with pq.ParquetWriter(output / "frames.parquet.partial", frame_schema, compression="zstd") as fw, \
         pq.ParquetWriter(output / "signals.parquet.partial", signal_schema, compression="zstd") as sw:
        for frame in read_frames(source):
            record = _frame_record(frame)
            frames.append(record)
            signal = _signal_record(frame, record["pgn_candidate"], record["source_address_candidate"])
            if signal is not None:
                signals.append(signal)
                signal_count += 1
            count += 1
            if len(frames) >= batch_size:
                fw.write_table(pa.Table.from_pylist(frames, schema=frame_schema))
                frames.clear()
                if signals:
                    sw.write_table(pa.Table.from_pylist(signals, schema=signal_schema))
                    signals.clear()
            if limit is not None and count >= limit:
                break
        if frames:
            fw.write_table(pa.Table.from_pylist(frames, schema=frame_schema))
        if signals:
            sw.write_table(pa.Table.from_pylist(signals, schema=signal_schema))
    if not count:
        raise ValueError("No supported CAN data frames found")
    final_stat = source.stat()
    if (original_stat.st_size, original_stat.st_mtime_ns) != (final_stat.st_size, final_stat.st_mtime_ns):
        raise ValueError("Source file changed during the export")
    for name in ("frames.parquet", "signals.parquet"):
        (output / (name + ".partial")).replace(output / name)
    write_json(output / "manifest.json", {
        "source": source.name, "source_bytes": original_stat.st_size,
        "source_mtime_ns": original_stat.st_mtime_ns,
        "scope": "entire source" if limit is None else "first N frames in source order", "limit": limit,
        "frame_count": count, "signal_row_count": signal_count,
        "segment_id_is_trip_id": False, "time_reconstructed_across_segments": False,
        "definitions": "FMS-Standard version 04, 13.10.2017, four numeric signals",
    })
    print(f"Export: {count:,} frames, {signal_count:,} signal rows -> {output}", flush=True)


def export_compact(source: Path, output: Path, batch_size: int = 250_000):
    """Выгружает весь ASC в компактный frames.parquet пакетами по batch_size кадров.

    Сохраняет исходный порядок, время в микросекундах и канонические поля
    кадра. В manifest.json записывает сведения об ASC и число кадров по PGN.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    original = source.stat()
    schema = pa.schema([
        ("frame_index", pa.uint32()), ("segment_id", pa.uint16()),
        ("timestamp_us", pa.int64()), ("channel", pa.uint16()),
        ("can_id", pa.uint32()), ("is_extended", pa.bool_()),
        ("direction", pa.string()), ("pgn_candidate", pa.uint32()), ("data", pa.binary()),
    ], metadata={b"source": source.name.encode("utf-8"), b"time_unit": b"microseconds within segment"})
    output.mkdir(parents=True, exist_ok=True)
    target = output / "frames.parquet"
    partial = target.with_suffix(".parquet.partial")
    headers = []
    count = 0
    rows = []
    pgn_counts = Counter()
    with pq.ParquetWriter(partial, schema, compression="zstd", write_statistics=True) as writer:
        for frame in read_frames(source, headers):
            pgn = j1939_fields(frame.can_id, frame.extended)[0]
            pgn_counts[pgn] += 1
            rows.append({
                "frame_index": frame.index, "segment_id": frame.segment,
                "timestamp_us": frame.timestamp_us, "channel": frame.channel, "can_id": frame.can_id,
                "is_extended": frame.extended, "direction": frame.direction,
                "pgn_candidate": pgn, "data": frame.data,
            })
            count += 1
            if len(rows) == batch_size:
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
                rows.clear()
            if count % 2_000_000 == 0:
                print(f"Exported {count:,} frames", flush=True)
        if rows:
            writer.write_table(pa.Table.from_pylist(rows, schema=schema))
    if not count:
        raise ValueError("No supported CAN data frames found")
    current = source.stat()
    if (original.st_size, original.st_mtime_ns) != (current.st_size, current.st_mtime_ns):
        raise ValueError("Source file changed during the export")
    partial.replace(target)
    write_json(output / "manifest.json", {
        "source": source.name, "source_bytes": original.st_size,
        "source_mtime_ns": original.st_mtime_ns, "scope": "entire source",
        "frame_count": count, "columns": schema.names, "headers": headers,
        "pgn_counts": {pgn: total for pgn, total in pgn_counts.items() if pgn is not None},
        "standard_id_frame_count": pgn_counts[None],
    })
    print(f"Compact export: {count:,} frames -> {target}", flush=True)


def main():
    """Разбирает аргументы командной строки и запускает выбранную операцию.

    Команда profile строит сводку, export выгружает кадры и базовые сигналы,
    а compact сохраняет компактную таблицу всего лога.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("profile", "export", "compact"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--limit", type=int, default=100_000,
                       help="Export only: first N frames; default 100000")
    scope.add_argument("--all", action="store_true", help="Export only: convert the entire file")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    try:
        if args.command == "profile":
            profile(args.source, args.output)
        elif args.command == "export":
            export(args.source, args.output, None if args.all else args.limit)
        else:
            export_compact(args.source, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
