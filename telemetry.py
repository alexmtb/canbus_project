"""Декодирование полного CAN-лога Scania и расчёт результатов по заданию."""

from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from scania_log import SIGNALS_BY_PGN, write_json


# Определения SAE J1939-71 от марта 2011 года для PGN, встречающихся в логе.
# Порядок полей в кортеже — индекс первого байта с нуля, длина, масштаб, смещение и сдвиг битов.
FIELDS = {
    61440: {"retarder_torque_pct": (1, 1, 1, -125, None)},  # SPN 520
    61441: {"brake_pedal_pct": (1, 1, .4, 0, None)},        # SPN 521
    61442: {"output_shaft_rpm": (1, 2, .125, 0, None)},     # SPN 191
    61445: {"current_gear": (3, 1, 1, -125, None)},         # SPN 523
    65256: {"navigation_speed_kmh": (2, 2, 1/256, 0, None)},
    65258: {
        "axle_location": (0, 1, 1, 0, None),
        "axle_weight_kg": (1, 2, .5, 0, None),
        "trailer_weight_kg": (3, 2, 2, 0, None),
        "cargo_weight_kg": (5, 2, 2, 0, None),
    },
    65267: {
        "latitude": (0, 4, 1e-7, -210, None),
        "longitude": (4, 4, 1e-7, -210, None),
    },
}

# Определения FMS v04 от 13.10.2017. Базовые сигналы берём из scania_log.
for pgn in (61444, 65265, 65266):
    signal = SIGNALS_BY_PGN[pgn]
    FIELDS[pgn] = {
        signal.name: (signal.byte_start, signal.byte_count, signal.scale, signal.offset, None),
    }

FIELDS[61444]["actual_engine_torque_pct"] = (2, 1, 1, -125, None)  # SPN 513, с. 11
FIELDS[65265]["brake_switch"] = (3, 1, 1, 0, 4)                  # SPN 597, с. 35
FIELDS.update({
    65217: {"total_vehicle_distance_km": (0, 4, .005, 0, None)},  # SPN 917, с. 16
    65257: {"engine_total_fuel_l": (4, 4, .5, 0, None)},           # SPN 250, с. 9
    64777: {"engine_total_fuel_highres_l": (4, 4, .001, 0, None)}, # SPN 5054, с. 24
    61443: {"accelerator_pedal_pct": (1, 1, .4, 0, None)},         # SPN 91, с. 37
    65132: {"tachograph_speed_kmh": (6, 2, 1/256, 0, None)},        # SPN 1624, с. 17
    65269: {"ambient_air_temperature_c": (3, 2, .03125, -273, None)},  # SPN 171, с. 20
})

# Адрес отправителя позволяет сопоставлять показания разных блоков.
INDEX = ["frame_index", "segment_id", "timestamp_us", "source_address"]
VALUE_COLUMNS = [name for fields in FIELDS.values() for name in fields]
SCHEMA = pa.schema([
    ("frame_index", pa.uint32()), ("segment_id", pa.uint16()),
    ("timestamp_us", pa.int64()), ("source_address", pa.uint8()),
    *[(name, pa.float64()) for name in VALUE_COLUMNS],
    ("clock_utc", pa.timestamp("ms", tz="UTC")), ("utc_offset_min", pa.int16()),
])


def decode_clock(payload):
    """Декодирует время из полезной нагрузки PGN 65254.

    Возвращает время UTC и смещение местного времени в минутах. Если смещение
    не передано, второе значение равно None. При коротком кадре, неверной дате
    или формате, в котором UTC не подтверждён, возвращает два None.
    """
    if len(payload) < 8:
        return None, None
    seconds, minute, hour, month, day, year, minute_offset, hour_offset = payload
    if not (0x66 <= hour_offset <= 0x94 or hour_offset == 0xf9) or seconds >= 240 or year > 250:
        return None, None
    offset = (hour_offset - 125) * 60 + minute_offset - 125 if (
        hour_offset != 0xf9 and 66 <= minute_offset <= 184
    ) else None
    try:
        stamp = datetime(1985 + year, month, (day + 3) // 4, hour, minute, tzinfo=timezone.utc)
    except ValueError:
        return None, None
    return stamp + timedelta(seconds=seconds / 4), offset


def decode_frame_batch(batch: pa.RecordBatch) -> pa.Table:
    """Преобразует пакет кадров Arrow в таблицу телеметрии проекта.

    Оставляет кадры с поддерживаемыми PGN, извлекает адрес отправителя
    из CAN ID, преобразует байты SPN в физические величины и декодирует
    бортовые часы. Служебные значения и отсутствующие поля оставляет пустыми.
    """
    wanted = pa.array([*FIELDS, 65254], type=pa.uint32())
    batch = batch.filter(pc.is_in(batch["pgn_candidate"], value_set=wanted))
    ids = batch["can_id"].to_numpy()
    pgns = batch["pgn_candidate"].to_numpy()
    payloads = batch["data"].to_pylist()
    arrays = {name: batch[name] for name in INDEX[:-1]}
    arrays["source_address"] = pa.array(ids & 255, type=pa.uint8())
    values = np.full((len(VALUE_COLUMNS), len(batch)), np.nan)
    value_indices = {name: i for i, name in enumerate(VALUE_COLUMNS)}
    # Дополняем короткие CAN-кадры до восьми байтов для обработки массивом.
    # Исходная длина нужна, чтобы заполнители не стали показаниями.
    lengths = np.fromiter(map(len, payloads), dtype=np.uint8)
    payload_matrix = np.frombuffer(b"".join(data.ljust(8, b"\xff") for data in payloads),
                                   dtype=np.uint8).reshape(-1, 8)
    for pgn, fields in FIELDS.items():
        positions = np.flatnonzero(pgns == pgn)
        data = payload_matrix[positions]
        for name, (start, width, scale, offset, shift) in fields.items():
            end = start + width
            raw = data[:, start:end].astype(np.uint32) @ (256 ** np.arange(width, dtype=np.uint32))
            valid = lengths[positions] >= end
            if shift is not None:
                raw = (raw >> shift) & 3
                valid &= raw < 2
            else:
                valid &= data[:, end - 1] < 251
            values[value_indices[name], positions[valid]] = raw[valid].astype(float) * scale + offset
    for name, column in zip(VALUE_COLUMNS, values):
        arrays[name] = pa.array(column, from_pandas=True)
    clocks = [None] * len(batch)
    offsets = [None] * len(batch)
    for index in np.flatnonzero(pgns == 65254):
        clocks[index], offsets[index] = decode_clock(payloads[index])
    arrays["clock_utc"], arrays["utc_offset_min"] = clocks, offsets
    return pa.Table.from_pydict(arrays, schema=SCHEMA)


def decode_telemetry(frames_path: Path, target: Path):
    """Читает компактный Parquet кадров пакетами и записывает расшифрованную телеметрию.

    Заменяет файл target после завершения записи и возвращает количество
    записанных строк.
    """
    frame_fields = ["frame_index", "segment_id", "timestamp_us", "can_id", "pgn_candidate", "data"]
    partial = target.with_suffix(".parquet.partial")
    count = 0
    with pq.ParquetWriter(partial, SCHEMA, compression="zstd") as writer:
        for batch in pq.ParquetFile(frames_path).iter_batches(batch_size=250_000, columns=frame_fields):
            table = decode_frame_batch(batch)
            writer.write_table(table)
            count += len(table)
    partial.replace(target)
    return count


def read_signal(path, name, address=None):
    """Читает непустые значения поля name из Parquet телеметрии.

    Возвращает таблицу с индексом кадра, участком, временем и адресом.
    Если задан address, оставляет только данные этого отправителя.
    """
    filters = ds.field(name).is_valid()
    if address is not None:
        filters &= ds.field("source_address") == address
    return pd.read_parquet(path, columns=[*INDEX, name], filters=filters)


def _join_nearest(left, right, columns, tolerance_us):
    """Добавляет к левой таблице поля из ближайших по времени кадров правой таблицы.

    Ищет совпадения внутри одного segment_id с допуском tolerance_us
    в микросекундах. При отсутствии совпадения оставляет добавленные поля
    пустыми. Результат упорядочивает по frame_index.
    """
    return pd.merge_asof(
        left.sort_values("timestamp_us"),
        right[["segment_id", "timestamp_us", *columns]].sort_values("timestamp_us"),
        on="timestamp_us", by="segment_id", direction="nearest", tolerance=tolerance_us,
    ).sort_values("frame_index")


def counter_stats(series, field, max_rate):
    """Возвращает разницу крайних значений счётчика и статистику его приращений.

    Оценивает соседние отсчёты в порядке записи. Внутри участка учитывает
    неотрицательные приращения при положительном интервале, если скорость
    изменения не превышает max_rate единиц в секунду. Шаги на границах
    участков и число отклонённых приращений показывает отдельно.
    """
    elapsed = series["timestamp_us"].diff() / 1e6
    delta = series[field].diff()
    inside = series["segment_id"].eq(series["segment_id"].shift())
    valid = inside & elapsed.gt(0) & delta.ge(0) & delta.le(max_rate * elapsed)
    boundaries = delta.loc[~inside].iloc[1:]
    return {
        "within_segments": float(delta[valid].sum()),
        "rejected_within_segments": int((inside & ~valid).sum()),
        "boundary_delta": float(boundaries.sum()),
        "negative_boundary_steps": int(boundaries.lt(0).sum()),
        "largest_boundary_step": float(boundaries.max()) if not boundaries.empty else 0.0,
        "delta": float(series[field].iloc[-1] - series[field].iloc[0]),
        "first_value": float(series[field].iloc[0]),
        "last_value": float(series[field].iloc[-1]),
    }


def load_positions(path):
    """Читает GPS-точки отправителя 0x4A из Parquet телеметрии.

    Возвращает строки с широтой от −90 до 90 градусов и долготой от −180
    до 180 градусов. Исключает точки с обеими нулевыми координатами.
    """
    gps = pd.read_parquet(path, columns=[*INDEX, "latitude", "longitude"],
                          filters=(ds.field("source_address") == 74) & ds.field("latitude").is_valid()
                          & ds.field("longitude").is_valid())
    return gps[gps.latitude.between(-90, 90) & gps.longitude.between(-180, 180)
              & ~(gps.latitude.eq(0) & gps.longitude.eq(0))]


def load_clock(path, address=0x17):
    """Читает время UTC и смещение местного времени для указанного отправителя.

    Оставляет записи с заполненным временем UTC. По умолчанию читает адрес 0x17.
    """
    return pd.read_parquet(path, columns=[*INDEX, "clock_utc", "utc_offset_min"],
                            filters=ds.field("clock_utc").is_valid() & (ds.field("source_address") == address))


def calculate_speed(path):
    """Готовит ряды скорости и среднего ускорения по колёсному датчику.

    Преобразует км/ч в м/с и делит изменение скорости за десять отсчётов
    на фактическое время между ними. Принимает окна от 0,9 до 1,1 секунды
    внутри одного участка. Возвращает таблицу с шагами времени и ускорением.
    """
    speed = read_signal(path, "wheel_speed_kmh", 39)
    speed["speed_mps"] = speed["wheel_speed_kmh"] / 3.6
    speed_window = speed.groupby("segment_id", sort=False)
    speed["dt_s"] = speed_window["timestamp_us"].diff() / 1e6
    # Окно около секунды сглаживает скачки от дискретности скорости.
    # Окна считаются отдельно внутри каждого участка записи.
    window_dt = speed["window_dt_s"] = speed_window["timestamp_us"].diff(10) / 1e6
    speed["window_dv_mps"] = speed_window["speed_mps"].diff(10)
    speed["accel_mps2"] = (speed["window_dv_mps"] / window_dt).where(
        window_dt.between(.9, 1.1)
    )
    return speed


def find_events(path, speed, gps, clock):
    """Находит кадры с наибольшей скоростью и наименьшим средним ускорением.

    Возвращает по строке на событие. Подбирает координаты, время бортовых
    часов и скорости навигации и тахографа в том же участке с допуском
    до 1,5 секунды. Сохраняет разницу времени события и GPS-точки.
    """
    max_speed = speed.loc[[speed["speed_mps"].idxmax()]]
    max_braking = speed.loc[[speed["accel_mps2"].idxmin()]]
    events = _join_nearest(pd.concat([max_speed, max_braking]).assign(
        event=["Максимальная скорость", "Максимальное замедление"]
    ), gps, ["latitude", "longitude"], 1_500_000)
    events = _join_nearest(events, clock, ["clock_utc", "utc_offset_min"], 1_500_000)
    gps_for_events = gps.assign(gps_timestamp_us=gps.timestamp_us)
    events = _join_nearest(events, gps_for_events, ["gps_timestamp_us"], 1_500_000)
    events["gps_time_error_s"] = (events.timestamp_us - events.gps_timestamp_us).abs() / 1e6
    events["local_time"] = (
        events.clock_utc.dt.tz_localize(None) + pd.to_timedelta(events.utc_offset_min, unit="m")
    )
    for field, address in [("tachograph_speed_kmh", 238), ("navigation_speed_kmh", 74)]:
        events = _join_nearest(events, read_signal(path, field, address), [field], 1_500_000)
    return events


def load_braking_episode(path, speed, braking):
    """Возвращает окно скорости от 15 секунд до события до 15 секунд после него.

    К каждому отсчёту внутри участка подбирает ближайшие показания ретардера,
    положения педали и выключателя тормоза с допуском до 200 мс.
    Относительное время отсчитывает от события торможения.
    """
    episode = speed[speed.segment_id.eq(braking.segment_id)
                    & speed.timestamp_us.between(braking.timestamp_us - 15_000_000,
                                                 braking.timestamp_us + 15_000_000)].copy()
    episode["relative_s"] = (episode.timestamp_us - braking.timestamp_us) / 1e6
    for name, address in [("retarder_torque_pct", 41), ("brake_switch", 39), ("brake_pedal_pct", 11)]:
        episode = _join_nearest(episode, read_signal(path, name, address), [name], 200_000)
    return episode


TRIP_COUNTERS = {
    "distance": ("total_vehicle_distance_km", 0xEE, .05),
    "fuel": ("engine_total_fuel_highres_l", 0x00, .06),
    "fuel_lowres": ("engine_total_fuel_l", 0x00, .6),
}
WEIGHT_FIELDS = ["axle_location", "axle_weight_kg", "trailer_weight_kg", "cargo_weight_kg"]


def load_weights(path):
    """Читает поля массы вместе с номерами кадров и адресами отправителей.

    Выбирает строки с заполненным кодом позиции оси. Возвращаемые поля
    нагрузки на ось, массы прицепа и груза могут содержать пропуски.
    """
    return pd.read_parquet(path, columns=[*INDEX, *WEIGHT_FIELDS],
                             filters=ds.field("axle_location").is_valid())


def summarize_weights(weight):
    """Считает минимум, медиану, максимум и число измерений для полей массы.

    Группирует значения отдельно по адресу отправителя и коду позиции оси.
    """
    return weight.groupby(["source_address", "axle_location"])[WEIGHT_FIELDS[1:]].agg(
        ["min", "median", "max", "count"]
    )


def align_fuel_signals(path):
    """Привязывает к отсчётам часового расхода показания других сигналов.

    Сопоставляет скорость, обороты, положение акселератора, передачу и момент
    по ближайшему времени в одном участке. Для каждого сигнала использует
    свой адрес отправителя и допуск по времени.
    """
    flow = read_signal(path, "fuel_rate_lph", 0)
    for field, address, tolerance in [
        ("wheel_speed_kmh", 39, 200_000), ("engine_speed_rpm", 0, 100_000),
        ("accelerator_pedal_pct", 0, 150_000), ("current_gear", 3, 200_000),
        ("actual_engine_torque_pct", 0, 100_000),
    ]:
        flow = _join_nearest(flow, read_signal(path, field, address), [field], tolerance)
    return flow


def find_zero_fuel(flow):
    """Выделяет отсчёты с признаками движения на передаче без расхода топлива.

    Отбирает расход 0 л/ч, скорость выше 10 км/ч, обороты выше 800 об/мин,
    положительную передачу и положение акселератора не выше 0,4 процента.
    Возвращает строки и оценку длительности в секундах по соседним отсчётам
    в пределах одного участка.
    """
    coast = flow[flow["fuel_rate_lph"].eq(0) & flow["wheel_speed_kmh"].gt(10)
                 & flow["accelerator_pedal_pct"].le(.4) & flow["engine_speed_rpm"].gt(800)
                 & flow["current_gear"].gt(0)]
    coast_intervals = flow["timestamp_us"].diff().div(1e6)
    coast_time = coast_intervals[coast_intervals.index.isin(coast.index)
                                 & flow.segment_id.eq(flow.segment_id.shift())
                                 & coast_intervals.between(.05, .25)].sum()
    return coast, float(coast_time)


def final_drive_samples(path, speed):
    """Оценивает отношение передаточного числа к длине качения шины.

    Сопоставляет скорость от 50 до 85 км/ч с оборотами выходного вала КПП
    при допуске 30 мс. Делит положительные обороты в минуту на скорость
    в м/с, умноженную на 60. Возвращает отдельные оценки в обратных метрах.
    """
    shaft = _join_nearest(speed.loc[speed.wheel_speed_kmh.between(50, 85)],
                          read_signal(path, "output_shaft_rpm", 3), ["output_shaft_rpm"], 30_000)
    shaft = shaft.loc[shaft.output_shaft_rpm.gt(0)].copy()
    shaft["ratio_per_m"] = shaft.output_shaft_rpm / (shaft.speed_mps * 60)
    return shaft


def analyse(path: Path, profile: dict):
    """Рассчитывает показатели задания из полного Parquet телеметрии и сводки ASC.

    Возвращает сводку расчётов, таблицы экстремальных событий и эпизода
    торможения, GPS-трек, статистику массы и отсчёты нулевого расхода.
    """
    gps = load_positions(path)
    clock = load_clock(path)
    trip_clock = clock.clock_utc.iloc[[0, -1]]
    clock_span = (trip_clock.iloc[-1] - trip_clock.iloc[0]).total_seconds()
    speed = calculate_speed(path)
    events = find_events(path, speed, gps, clock)
    braking = events.loc[events.event.eq("Максимальное замедление")].iloc[0]
    episode = load_braking_episode(path, speed, braking)

    counters = {key: counter_stats(read_signal(path, field, address), field, max_rate)
                for key, (field, address, max_rate) in TRIP_COUNTERS.items()}
    distance = counters["distance"]
    fuel = counters["fuel"]
    fuel_lowres = counters["fuel_lowres"]
    years = sorted({int(year) for year in clock.clock_utc.dt.year.unique()})
    offsets = sorted({int(value) for value in clock.utc_offset_min.dropna().unique()})
    duration = profile["sum_segment_spans_s"]
    temp = read_signal(path, "ambient_air_temperature_c")
    weight = load_weights(path)
    mass = summarize_weights(weight)
    cargo = weight.loc[weight.source_address.eq(0x17), "cargo_weight_kg"]
    coast, coast_time = find_zero_fuel(align_fuel_signals(path))
    shaft = final_drive_samples(path, speed)
    summary = {
        "frames": profile["frame_count"], "pgns": profile["unique_pgn_candidates"],
        "segments": profile["segment_count"], "recorded_s": duration,
        "clock_span_s": clock_span, "clock_years": years, "utc_offsets_min": offsets,
        "clock_start_utc": trip_clock.iloc[0].isoformat(), "clock_end_utc": trip_clock.iloc[-1].isoformat(),
        "moving_s": float(speed.loc[speed.dt_s.between(.05, .25) & speed.wheel_speed_kmh.gt(1), "dt_s"].sum()),
        "distance": distance, "fuel": fuel, "fuel_lowres": fuel_lowres,
        "consumption_l_per_100km": 100 * fuel["delta"] / distance["delta"],
        "average_speed_kmh": distance["delta"] / clock_span * 3600,
        "temperature_c": [float(temp.ambient_air_temperature_c.min()), float(temp.ambient_air_temperature_c.max())],
        "gps_points": len(gps), "start": gps[["latitude", "longitude"]].iloc[0].tolist(),
        "finish": gps[["latitude", "longitude"]].iloc[-1].tolist(),
        "cargo_mass_kg": {"min": float(cargo.min()), "max": float(cargo.max()),
                          "median": float(cargo.median()), "count": int(cargo.count())},
        "coast_samples": len(coast), "coast_s": float(coast_time),
        "coast_rpm_median": float(coast.engine_speed_rpm.median()),
        "coast_torque_pct_median": float(coast.actual_engine_torque_pct.median()),
        "final_drive_per_rollout_m": shaft.ratio_per_m.quantile([.1, .5, .9]).tolist(),
        "final_drive_matches": len(shaft),
    }
    return summary, events, episode, gps, mass, coast


def write_braking_plot(episode, target):
    """Сохраняет SVG с четырьмя графиками эпизода торможения.

    На общей шкале времени показывает скорость, среднее ускорение, момент
    ретардера и ход педали тормоза. Ноль на оси соответствует пику замедления.
    """
    width, left, right, plot_height = 850, 77, 820, 92
    panels = [
        ("Скорость по колёсам, км/ч", "wheel_speed_kmh", "#176594", (0, 20, 40, 60, 80)),
        ("Ускорение за 1 с, м/с²", "accel_mps2", "#b33d27", (-2, -1.5, -1, -.5, 0, .5)),
        ("Момент ретардера, %", "retarder_torque_pct", "#175c48", (-80, -60, -40, -20, 0)),
        ("Рабочий тормоз, % хода педали", "brake_pedal_pct", "#7a3c82", (0, 10, 20, 30, 40)),
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 595" role="img" '
        'aria-label="Скорость, ускорение, момент ретардера и ход педали тормоза">',
        '<rect width="100%" height="100%" rx="8" fill="#fff"/>',
        '<g font-family="system-ui, sans-serif" fill="#203142">',
        '<text x="35" y="30" font-size="21" font-weight="650">Эпизод максимального замедления</text>',
    ]
    ticks = range(-15, 16, 5)
    for i, (label, field, color, levels) in enumerate(panels):
        low, high = levels[0], levels[-1]
        top = 67 + i * 125
        parts.append(f'<text x="{left}" y="{top - 7}" font-size="14" font-weight="600">{label}</text>')
        for value in levels:
            y = top + (high - value) / (high - low) * plot_height
            parts.append(f'<path d="M{left} {y:.1f}H{right}" stroke="#dce4ec"/>')
            parts.append(f'<text x="{left - 9}" y="{y + 4:.1f}" font-size="11" text-anchor="end">{value:.2g}</text>')
        for tick in ticks:
            x = left + (tick + 15) / 30 * (right - left)
            stroke = '#687b8d' if tick == 0 else '#dce4ec'
            parts.append(f'<path d="M{x:.1f} {top}v{plot_height}" stroke="{stroke}"/>')
            if i == len(panels) - 1:
                parts.append(f'<text x="{x:.1f}" y="{top + plot_height + 18}" font-size="11" text-anchor="middle">{tick}</text>')
        points = []
        for xval, yval in episode[["relative_s", field]].itertuples(index=False, name=None):
            if pd.isna(yval):
                parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(points)}"/>')
                points.clear()
                continue
            x = left + (xval + 15) / 30 * (right - left)
            y = top + (high - yval) / (high - low) * plot_height
            points.append(f"{x:.1f},{y:.1f}")
        if points:
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(points)}"/>')
    parts.append('<text x="450" y="581" font-size="13" text-anchor="middle">Время относительно пика замедления, с</text>')
    parts.append('</g></svg>')
    target.write_text("\n".join(parts), encoding="utf-8")


def write_route(gps, events, target):
    """Сохраняет GPS-трек с отметками событий в SVG и HTML.

    SVG показывает трек на координатной сетке. HTML добавляет интерактивную
    карту OpenStreetMap и позволяет посмотреть координаты отметок.
    """
    from html import escape
    from math import cos, radians

    coords = gps[["latitude", "longitude"]].round(7).to_numpy()
    markers = [
        ("Начало записи", *coords[0], "#11634c"),
        ("Конец записи", *coords[-1], "#11634c"),
        *[(row.event, row.latitude, row.longitude, color)
          for row, color in zip(events.itertuples(index=False), ["#aa5800", "#b63242"])
          if pd.notna(row.latitude)],
    ]
    south, west = coords.min(axis=0)
    north, east = coords.max(axis=0)
    scale = 455 / (north - south)
    longitude_scale = scale * cos(radians((north + south) / 2))
    grid_right = round((east - west) * longitude_scale + 124)
    legend_x = grid_right + 45
    width = legend_x + 280

    def project(lat, lon):
        """Переводит широту и долготу в координаты SVG на плоской сетке.

        Долготу масштабирует по косинусу средней широты маршрута.
        """
        return 100 + (lon - west) * longitude_scale, 83 + (north - lat) * scale

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 610" role="img" '
        'aria-label="Трек М-4 Дон с координатами событий">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<g font-family="system-ui, sans-serif" fill="#203142">',
        '<text x="25" y="32" font-size="21" font-weight="650">GPS-трек по М-4 «Дон»</text>',
        '<text x="25" y="55" font-size="13">Московская область → Воронежская область</text>',
    ]
    for lat in range(int(south) + 1, int(north) + 1):
        _, y = project(lat, west)
        svg.append(f'<path d="M90 {y:.1f}H{grid_right}" stroke="#dce4ec"/>')
        svg.append(f'<text x="83" y="{y+4:.1f}" text-anchor="end" font-size="12">{lat}° с. ш.</text>')
    for lon in np.arange(np.ceil(west * 2) / 2, east, .5):
        x, _ = project(north, lon)
        svg.append(f'<path d="M{x:.1f} 77V555" stroke="#dce4ec"/>')
        svg.append(f'<text x="{x:.1f}" y="576" text-anchor="middle" font-size="12">{lon:g}°</text>')
    svg.append(f'<text x="{(90+grid_right)/2:.1f}" y="594" text-anchor="middle" font-size="12">Восточная долгота</text>')
    points = " ".join(f"{x:.2f},{y:.2f}" for x, y in (project(lat, lon) for lat, lon in coords))
    svg.append(f'<polyline points="{points}" fill="none" stroke="#176594" stroke-width="2.6" stroke-linejoin="round"/>')
    for index, (label, lat, lon, color) in enumerate(markers, 1):
        x, y = project(lat, lon)
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.5" fill="{color}" stroke="#fff" stroke-width="1.2"/>')
        svg.append(f'<text x="{x+10:.2f}" y="{y+4:.2f}" font-size="13" fill="{color}">{index}</text>')
        row_y = 153 + 65 * index
        svg.append(f'<text x="{legend_x}" y="{row_y}" font-size="15" fill="{color}">{index}. {escape(label)}</text>')
        svg.append(f'<text x="{legend_x + 18}" y="{row_y+19}" font-size="12">{lat:.5f}° с. ш., {lon:.5f}° в. д.</text>')
    svg.append('</g></svg>')
    target.with_suffix(".svg").write_text("\n".join(svg), encoding="utf-8")
    target.with_suffix(".html").write_text("""<!doctype html>
<html lang="ru">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scania R440 · GPS-трек по М-4 «Дон»</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
body{font:15px system-ui,sans-serif;margin:0;color:#203142}
header{padding:12px 20px}
h1{font-size:20px;margin:0 0 4px}
#map{height:calc(100vh - 78px);min-height:300px;background:#edf2f6}
#fallback{max-width:570px;margin:12px auto;padding:0 12px}
#fallback svg{display:block;width:100%;height:auto}
#tile-status{position:absolute;z-index:1000;right:12px;top:82px;padding:8px 12px;background:white;border-radius:6px}
</style>
<header><h1>GPS-трек Scania R440 по М-4 «Дон»</h1>
Увеличьте масштаб и нажмите на точку, чтобы увидеть координаты.</header>
<div id="map" aria-label="Карта маршрута"></div>
<div id="tile-status" role="status" hidden>Подложка OpenStreetMap не загрузилась.</div>
<div id="fallback" hidden><p>Для интерактивной карты нужен доступ к интернету.</p>
""" + "\n".join(svg) + """</div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const positions = """ + json.dumps(coords.tolist(), allow_nan=False) + """;
const marks = """ + json.dumps(markers, ensure_ascii=False, allow_nan=False) + """;
if (!window.L) {
  document.getElementById('map').hidden = true;
  document.getElementById('fallback').hidden = false;
} else {
  const map = L.map('map', {scrollWheelZoom: window.self === window.top});
  const tileStatus = document.getElementById('tile-status');
  const tiles = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19,
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a> contributors'
  });
  let hasBaseMap = false;
  tiles.on('tileload', () => {
    hasBaseMap = true;
    tileStatus.hidden = true;
  });
  tiles.on('tileerror', () => {
    if (!hasBaseMap) tileStatus.hidden = false;
  });
  tiles.addTo(map);
  L.polyline(positions, {color: '#fff', opacity: .9, weight: 7, interactive: false}).addTo(map);
  const route = L.polyline(positions, {color: '#176594', opacity: .95, weight: 4}).addTo(map);
  map.fitBounds(route.getBounds(), {padding: [30, 30]});
  for (const [label, lat, lon, color] of marks) {
    const popup = document.createElement('div');
    popup.append(label, document.createElement('br'), lat.toFixed(6) + ', ' + lon.toFixed(6));
    L.circleMarker([lat, lon], {radius: 7, color: '#fff', weight: 2, fillColor: color, fillOpacity: 1})
      .addTo(map).bindPopup(popup);
  }
}
</script>
</html>
""", encoding="utf-8")


def build_report(root: Path, *, rebuild_telemetry: bool = False):
    """Проверяет согласованность Parquet кадров, манифеста и сводки ASC.

    При необходимости строит телеметрию из кадров. Флаг rebuild_telemetry
    запускает её пересборку принудительно. Сохраняет отчёт, карту и графики
    в папке output и возвращает словарь итоговых показателей.
    """
    full = root / "output"
    inventory = json.loads((full / "profile.json").read_text(encoding="utf-8"))
    manifest = json.loads((full / "manifest.json").read_text(encoding="utf-8"))
    frame_path = full / "frames.parquet"
    frame_count = pq.ParquetFile(frame_path).metadata.num_rows
    if any(manifest[field] != inventory[field] for field in ("source", "source_bytes", "source_mtime_ns", "frame_count")):
        raise ValueError("Полный Parquet и инвентаризация относятся к разным версиям ASC")
    pgn_counts = Counter()
    for stream in inventory["messages"]:
        if stream["pgn_candidate"] is not None:
            pgn_counts[str(stream["pgn_candidate"])] += stream["count"]
    if frame_count != inventory["frame_count"] or manifest["pgn_counts"] != pgn_counts:
        raise ValueError("Инвентаризация не соответствует полному Parquet")
    telemetry = full / "telemetry.parquet"
    if rebuild_telemetry or not telemetry.exists() or telemetry.stat().st_mtime_ns < frame_path.stat().st_mtime_ns:
        count = decode_telemetry(frame_path, telemetry)
        print(f"Decoded {count:,} telemetry rows -> {telemetry}", flush=True)

    summary, events, episode, gps, _, _ = analyse(telemetry, inventory)
    summary["telemetry_rows"] = pq.ParquetFile(telemetry).metadata.num_rows
    episode_fields = ["relative_s", "wheel_speed_kmh", "accel_mps2",
                      "retarder_torque_pct", "brake_switch", "brake_pedal_pct"]
    summary["events"] = json.loads(events[[
        "event", "frame_index", "segment_id", "timestamp_us", "local_time", "latitude", "longitude",
        "gps_time_error_s", "wheel_speed_kmh", "tachograph_speed_kmh", "navigation_speed_kmh", "accel_mps2",
    ]].to_json(orient="records", date_format="iso", double_precision=8))
    summary["braking_episode"] = json.loads(episode[episode_fields].loc[
        episode.relative_s.abs().le(0.000001)
    ].to_json(orient="records"))[0]
    write_braking_plot(episode, full / "braking.svg")
    write_route(gps, events, full / "route")
    write_json(full / "trip_summary.json", summary)
    print(f"Trip report data -> {full / 'trip_summary.json'}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-telemetry", action="store_true",
                        help="Decode the full frame export again before recalculating the report")
    build_report(Path(__file__).resolve().parent, rebuild_telemetry=parser.parse_args().rebuild_telemetry)
