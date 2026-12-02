"""Lecteur FIT / GPX minimal, sans dépendance externe.

Lit les fichiers .fit, .fit.gz et .gpx et renvoie un résumé par activité
(message « session » du FIT) ainsi que, si demandé, les points enregistrés.
"""
from __future__ import annotations

import gzip
import struct
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

FIT_EPOCH = 631065600  # 1989-12-31 00:00:00 UTC en secondes Unix
SEMICIRCLE = 180.0 / 2**31

SPORTS = {
    0: "generic", 1: "running", 2: "cycling", 3: "transition", 4: "fitness_equipment",
    5: "swimming", 6: "basketball", 10: "training", 11: "walking", 12: "cross_country_skiing",
    13: "alpine_skiing", 15: "rowing", 17: "hiking", 21: "e_biking", 37: "padel",
}

# type de base FIT -> (format struct, valeur invalide)
BASE_TYPES = {
    0: ("B", 0xFF), 1: ("b", 0x7F), 2: ("B", 0xFF), 3: ("h", 0x7FFF), 4: ("H", 0xFFFF),
    5: ("i", 0x7FFFFFFF), 6: ("I", 0xFFFFFFFF), 8: ("f", None), 9: ("d", None),
    10: ("B", 0x00), 11: ("H", 0x0000), 12: ("I", 0x00000000),
    14: ("q", 0x7FFFFFFFFFFFFFFF), 15: ("Q", 0xFFFFFFFFFFFFFFFF), 16: ("Q", 0),
}


def _read_bytes(path: Path) -> bytes:
    data = path.read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return data


def _decode_fit(data: bytes, wanted: set[int]):
    """Renvoie la liste des messages (num_global, {champ: valeur}) demandés."""
    if len(data) < 14 or data[8:12] != b".FIT":
        raise ValueError("pas un fichier FIT")
    header_size = data[0]
    data_size = struct.unpack_from("<I", data, 4)[0]
    pos, end = header_size, min(len(data), header_size + data_size)
    defs: dict[int, dict] = {}
    out = []
    while pos < end:
        hdr = data[pos]
        pos += 1
        if hdr & 0x80:  # en-tête à horodatage compressé
            local = (hdr >> 5) & 0x03
        elif hdr & 0x40:  # message de définition
            local = hdr & 0x0F
            arch = data[pos + 1]
            endian = ">" if arch == 1 else "<"
            gnum = struct.unpack_from(endian + "H", data, pos + 2)[0]
            nfields = data[pos + 4]
            pos += 5
            fields = []
            for _ in range(nfields):
                fields.append((data[pos], data[pos + 1], data[pos + 2] & 0x1F))
                pos += 3
            dev_size = 0
            if hdr & 0x20:
                ndev = data[pos]
                pos += 1
                for _ in range(ndev):
                    dev_size += data[pos + 1]
                    pos += 3
            defs[local] = {"g": gnum, "e": endian, "f": fields, "dev": dev_size}
            continue
        else:
            local = hdr & 0x0F
        d = defs.get(local)
        if d is None:
            raise ValueError("message de données sans définition")
        rec = {}
        keep = d["g"] in wanted
        for num, size, btype in d["f"]:
            if keep and btype in BASE_TYPES and btype not in (7, 13):
                fmt, invalid = BASE_TYPES[btype]
                width = struct.calcsize(fmt)
                if size == width:
                    val = struct.unpack_from(d["e"] + fmt, data, pos)[0]
                    if invalid is None or val != invalid:
                        rec[num] = val
            pos += size
        pos += d["dev"]
        if keep:
            out.append((d["g"], rec))
    return out


def read_messages(path: Path, wanted) -> list[tuple[int, dict]]:
    """Messages FIT bruts (numéro global, {numéro de champ: valeur}) pour un fichier."""
    return _decode_fit(_read_bytes(Path(path)), set(wanted))


def _ts(v):
    return None if v is None else datetime.fromtimestamp(v + FIT_EPOCH, tz=timezone.utc)


def read_fit(path: Path, with_records: bool = False) -> dict:
    msgs = _decode_fit(_read_bytes(path), {18, 20} if with_records else {18})
    sessions = [m for g, m in msgs if g == 18]
    if not sessions:
        return {}
    # Plusieurs sessions (ex. triathlon) : on cumule les valeurs additives.
    s = sessions[0]
    sport = SPORTS.get(s.get(5), f"sport_{s.get(5)}")
    total = lambda k, scale=1.0: sum(x.get(k, 0) for x in sessions) / scale
    summary = {
        "fichier": Path(path).name,
        "debut": _ts(s.get(2) or s.get(253)),
        "sport": sport,
        "duree_s": total(8, 1000),
        "duree_totale_s": total(7, 1000),
        "distance_m": total(9, 100),
        "denivele_pos_m": total(22),
        "calories": total(11),
        "fc_moy": s.get(16),
        "fc_max": max((x.get(17, 0) for x in sessions), default=0) or None,
        "puissance_moy": s.get(20),
        "cadence_moy": s.get(18),
        "vitesse_moy_ms": (s.get(14) or 0) / 1000 or None,
    }
    if with_records:
        summary["points"] = [
            {
                "t": _ts(r.get(253)),
                "lat": r[0] * SEMICIRCLE if 0 in r else None,
                "lon": r[1] * SEMICIRCLE if 1 in r else None,
                "fc": r.get(3),
                "vitesse_ms": (r.get(73) or r.get(6) or 0) / 1000 or None,
                "alt_m": ((r.get(78) or r.get(2)) / 5 - 500) if (78 in r or 2 in r) else None,
            }
            for g, r in msgs
            if g == 20
        ]
    return summary


def read_gpx(path: Path) -> dict:
    root = ET.fromstring(_read_bytes(path))
    ns = {"g": root.tag.split("}")[0].strip("{")}
    pts = root.findall(".//g:trkpt", ns)
    if not pts:
        return {}
    import math

    def hav(a, b):
        r = 6371000
        p1, p2 = math.radians(a[0]), math.radians(b[0])
        dp, dl = p2 - p1, math.radians(b[1] - a[1])
        h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 2 * r * math.asin(math.sqrt(h))

    coords, times = [], []
    for p in pts:
        coords.append((float(p.get("lat")), float(p.get("lon"))))
        t = p.find("g:time", ns)
        times.append(datetime.fromisoformat(t.text.replace("Z", "+00:00")) if t is not None else None)
    dist = sum(hav(coords[i], coords[i + 1]) for i in range(len(coords) - 1))
    dur = (times[-1] - times[0]).total_seconds() if times[0] and times[-1] else 0
    return {
        "fichier": Path(path).name,
        "debut": times[0],
        "sport": "inconnu (gpx)",
        "duree_s": dur,
        "duree_totale_s": dur,
        "distance_m": dist,
    }


def read_activity(path: Path, with_records: bool = False) -> dict:
    name = Path(path).name.lower()
    if name.endswith(".gpx") or name.endswith(".gpx.gz"):
        return read_gpx(Path(path))
    return read_fit(Path(path), with_records)
