"""homr 가 읽지 않는 것을 보탠다: 단과 마디선의 위치, 코드 이름, 가사와 제목이 있는 자리.
맥의 파이썬과 브라우저(Pyodide)에서 같은 코드를 쓴다."""
import json, re
import cv2
import numpy as np

CHORD = re.compile(r"^[A-G][#b]?(m(?!aj)|maj|M|dim|aug|\+|°|ø)?(2|4|5|6|7|9|11|13|69)?(\(?(sus[24]?|add[249]|maj7|[#b]5|[#b]9|omit3|no3)\)?)*(/[A-G][#b]?)?$")
CHARS = "ABCDEFGmsuajdibgo#♯♭/()0123456789+°øM⁴⁷²⁶="
NORM = str.maketrans("♯♭（）⁴⁷²⁶", "#b()4726")


def staves_of(b):
    h, w = b.shape
    k = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((1, w // 14), np.uint8))
    prof = k.sum(1).astype(int)
    if prof.max() == 0:
        return []
    rows = np.flatnonzero(prof > prof.max() * 0.45)
    ys = [int(x.mean()) for x in np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1) if len(x)]
    out, i = [], 0
    while i + 4 < len(ys):
        d = np.diff(ys[i:i + 5])
        if d.max() - d.min() <= 3 and d.mean() < 40:
            cols = np.flatnonzero(k[ys[i] - 1:ys[i + 4] + 2].sum(0) >= 4)
            out.append({"y": [int(v) for v in ys[i:i + 5]], "x0": int(cols[0]), "x1": int(cols[-1])})
            i += 5
        else:
            i += 1
    return out


def headed(b, top, bot, c0, c1, sp):
    """세로줄에 음표 머리가 붙어 있으면 마디선이 아니라 음표 기둥이다."""
    n = 0
    for y in range(top + 2, bot - 1):
        row, a, z = b[y], c0, c1
        while a > 0 and row[a - 1]:
            a -= 1
        while z + 1 < len(row) and row[z + 1]:
            z += 1
        n += 0.4 * sp < z - a < 3 * sp
    return n > 0.12 * sp


def barlines(b, top, bot, x0, x1, sp, single):
    seg = b[top:bot + 1]
    seg = np.maximum(seg, np.maximum(np.roll(seg, 1, 1), np.roll(seg, -1, 1)))
    c = np.flatnonzero(seg.mean(0) > 0.97)
    if not len(c):
        return []
    xs = []
    for g in np.split(c, np.flatnonzero(np.diff(c) > sp * 1.3) + 1):
        if single:
            r = int(sp * 0.8)
            if b[max(0, top - r):top - 2, g[0]:g[-1] + 1].max(1).mean() > 0.5 or b[bot + 3:bot + r, g[0]:g[-1] + 1].max(1).mean() > 0.5:
                continue
        m = int(g.mean())
        if single and m < x1 - 1.5 * sp and headed(b, top, bot, int(g[0]), int(g[-1]), sp):
            continue
        if x0 + 6 * sp < m <= x1 + sp:
            xs.append(m)
    return xs


def pieces(b, y0, y1, x0, x1, sp):
    """영역 안의 글자 덩어리. 위아래 경계에 닿은 것(음표 기둥, 덧줄)은 버린다."""
    y0, y1 = max(0, int(y0)), int(y1)
    n, _, st, _ = cv2.connectedComponentsWithStats(b[y0:y1, x0:x1].copy(), connectivity=8)
    out = []
    for x, y, w, h, a in st[1:]:
        if y <= 0 or y + h >= y1 - y0 or h > 3.4 * sp or w > 6 * sp or a < 6:
            continue
        out.append((int(x + x0), int(y + y0), int(w), int(h)))
    return out


def join(ps, gap, vgap):
    """가로로 가깝고 세로로 겹치는 덩어리를 한 낱말로 묶는다."""
    ps = sorted(ps)
    groups = []
    for p in ps:
        best = None
        for g in groups:
            if p[0] - g[2] <= gap and p[1] < g[3] + vgap and p[1] + p[3] > g[1] - vgap:
                best = g
        if best is None:
            groups.append([p[0], p[1], p[0] + p[2], p[1] + p[3], 1])
        else:
            best[0], best[1] = min(best[0], p[0]), min(best[1], p[1])
            best[2], best[3] = max(best[2], p[0] + p[2]), max(best[3], p[1] + p[3])
            best[4] += 1
    return groups


def syllable_boxes(ps, sp):
    """가사 줄의 글자마다 가운데 위치. 붙임표는 빼고, 절 번호('2.')는 한 글자로 센다."""
    size = float(np.percentile([y + h for _, y, _, h in ps], 90) - np.percentile([y for _, y, _, _ in ps], 10))
    out = []
    for x, y, w, h in sorted(ps):
        if out and max(x + w, out[-1][1]) - out[-1][0] <= 1.12 * size and x - out[-1][1] < 0.5 * size:
            q = out[-1]
            q[1], q[2], q[3] = max(q[1], x + w), min(q[2], y), max(q[3], y + h)
        else:
            out.append([x, x + w, y, y + h])
    return [(int(a), int(b)) for a, b, c, d in out if d - c > 0.55 * size and b - a > 0.3 * size]


def lyric_rows(b, st, n, x_off, width, sp):
    """단마다 가사 줄의 높이와 글자 덩어리를 찾는다. 글자가 한두 개뿐인 단은 같은 쪽의 다른 단에서 찾은 자리를 쓴다."""
    out, seen = [], []
    for k in range(0, len(st) - len(st) % n, n):
        grp = st[k:k + n]
        x0, x1 = min(s["x0"] for s in grp), max(s["x1"] for s in grp)
        L, R = max(0, x0 - int(sp)), min(width, x1 + int(2 * sp))
        foot = grp[0]["y"][4]
        y0 = foot + 0.2 * sp
        y1 = grp[1]["y"][0] - 0.1 * sp if n >= 2 else foot + 7 * sp
        allp = pieces(b, y0, y1, L, R, sp)
        if n == 2:  # 피아노 사이에는 이음줄이 있다. 글자보다 넓은 덩어리는 버린다
            allp = [p for p in allp if p[2] < 2.1 * sp]
        cover = np.zeros(int(y1 - y0) + 2, int)
        for p in allp:
            if 0.5 * sp <= p[3] <= 2.6 * sp and p[0] > x0 + 4 * sp:
                cover[p[1] - int(y0):p[1] + p[3] - int(y0)] += 1
        # 피아노 두 줄 사이는 넓고 음표가 내려오므로 가운데까지 본다. 노래 줄 아래는 가까운 곳만 본다
        lo, hi = 2.2 * sp, ((y1 - y0) - 2.2 * sp if n == 2 else 4.6 * sp)
        band, mid = cover[int(lo):int(hi)], None
        if len(band) and band.max() >= 3:
            rows = np.flatnonzero(band >= band.max() * 0.7)
            peak = int(lo) + int(np.median(np.split(rows, np.flatnonzero(np.diff(rows) > 0.4 * sp) + 1)[0]))  # 절이 여러 줄이면 첫 줄
            # 받침까지 들어가도록 글자가 이어지는 범위의 가운데를 쓴다
            a = z = peak
            low = max(2, band.max() * 0.3)
            while a > 0 and cover[a - 1] >= low and peak - a < 1.6 * sp:
                a -= 1
            while z + 1 < len(cover) and cover[z + 1] >= low and z - peak < 1.6 * sp:
                z += 1
            mid = int(y0) + (a + z) // 2
            seen.append((int(band.max()), mid - foot))
        out.append([allp, mid, foot, x0, int(band.max()) if len(band) else 0])
    if n == 2 and seen:  # 음표와 헷갈리지 않게, 글자가 많은 단의 높이를 기준으로 삼는다
        top = max(c for c, _ in seen)
        ref = float(np.median([o for c, o in seen if c >= top * 0.6]))
        for r in out:
            if r[1] is None or abs(r[1] - r[2] - ref) > 0.8 * sp or r[4] < top * 0.4:
                r[1] = int(r[2] + ref)
    res = []
    for allp, mid, foot, x0, _ in out:
        ps = [p for p in allp if mid is not None and abs(p[1] + p[3] / 2 - mid) < 1.25 * sp and p[0] > x0 + 4 * sp]
        res.append((allp, mid, ps if any(p[3] > 0.45 * sp for p in ps) else []))
    return res


class Reader:
    def __init__(self, session, characters):
        self.s = session
        self.name = "x"
        chars = [""] + list(characters) + [" "]
        self.keep = [0] + [i for i, c in enumerate(chars) if c and c in CHARS]
        self.chars = [chars[i] for i in self.keep]

    def read(self, img):
        h, w = img.shape[:2]
        w2 = max(48, int(round(48 * w / h)))
        r = cv2.resize(img, (w2, 48), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        r = np.pad(r, ((0, 0), (0, max(0, 160 - w2))), constant_values=255) / 127.5 - 1
        p = self.s.run(None, {"x": np.repeat(r[None, None], 3, 1).astype(np.float32)})[0][0][:, self.keep]
        best, conf = p.argmax(1), p.max(1)
        s, c, prev = "", [], 0
        for i, v in zip(best, conf):
            if i and i != prev:
                s += self.chars[i]
                c.append(float(v))
            prev = i
        return s.translate(NORM), (min(c) if c else 0.0)


def tidy(t):
    t = t.replace("SUS", "sus").replace("8us", "sus").strip("-+")
    t = re.sub(r"^([A-G][#b]?m?7?)\(?(sus[24]?)\)?", r"\1\2", t)
    return re.sub(r"\((add[249]|maj7)\)", r"\1", t)


def analyze(path, staves_per_system, reader):
    g = cv2.imread(path, 0)
    b = (g < 170).astype(np.uint8)
    st = staves_of(b)
    n = max(1, staves_per_system)
    res = {"width": int(g.shape[1]), "height": int(g.shape[0]), "systems": [], "chords": [], "lyrics": [], "title": None}
    if not st:
        return res, []
    sp = float(np.median([(s["y"][4] - s["y"][0]) / 4 for s in st]))
    res["space"] = sp
    crops = []
    rows = lyric_rows(b, st, n, 0, g.shape[1], sp)
    for k in range(0, len(st) - len(st) % n, n):
        grp = st[k:k + n]
        x0, x1 = min(s["x0"] for s in grp), max(s["x1"] for s in grp)
        top = grp[-2]["y"][0] if n >= 2 else grp[0]["y"][0]
        si = len(res["systems"])
        res["systems"].append({"staves": [s["y"] for s in grp], "x0": x0, "x1": x1,
                               "bars": barlines(b, top, grp[-1]["y"][4], x0, x1, sp, n == 1)})
        # 코드: 피아노가 있으면 피아노 윗단 위, 없으면 멜로디 위
        own = grp[1] if n >= 3 else grp[0]
        L, R = max(0, x0 - int(sp)), min(g.shape[1], x1 + int(2 * sp))
        allp, mid, words = rows[si]
        if n >= 3:
            ps = [p for p in allp if p[1] + p[3] / 2 > (mid + 1.25 * sp if mid else own["y"][0] - 7.5 * sp)]
        else:
            ps = pieces(b, own["y"][0] - (6.6 if n == 2 else 3.6) * sp, own["y"][0] - 0.25 * sp, L, R, sp)
        todo = join(ps, 0.62 * sp, 0.2 * sp)
        while todo:
            w = todo.pop()
            if w[3] - w[1] < 0.9 * sp or w[2] - w[0] < 0.7 * sp:
                continue
            m = int(0.28 * sp)
            t, c = reader.read(g[max(0, w[1] - m):w[3] + m, max(0, w[0] - m):w[2] + m])
            t = tidy(t)
            # 코드 글자가 음표 꼬리와 겹치면 뒤 글자가 떨어져 나간다. 바로 옆에 먹이 있으면 넓혀서 한 번 더 읽는다
            if CHORD.match(t) and b[w[1]:w[3], w[2] + 1:w[2] + int(1.1 * sp)].any():
                for k in (1.5, 1.1, 2.1):
                    t2, c2 = reader.read(g[max(0, w[1] - m):w[3] + m, max(0, w[0] - m):w[2] + int(k * sp)])
                    t2 = tidy(t2)
                    if len(t2) > len(t) and t2.startswith(t) and CHORD.match(t2):
                        t, c = t2, c2
                        break
            if CHORD.match(t):
                res["chords"].append({"system": si, "x": w[0], "x1": w[2], "y": w[1], "text": t, "conf": round(c, 3)})
            elif w[2] - w[0] > 4 * sp:  # 붙어 있는 두 코드는 가장 넓은 틈에서 나눈다
                ink = b[w[1]:w[3], w[0]:w[2]].any(0)
                z = np.flatnonzero(~ink)
                if len(z):
                    a = max(np.split(z, np.flatnonzero(np.diff(z) > 1) + 1), key=len)
                    if len(a) > 0.2 * sp:
                        todo += [[w[0], w[1], w[0] + int(a[0]), w[3], 1], [w[0] + int(a[-1]) + 1, w[1], w[2], w[3], 1]]
        # 가사 줄만 오려 문자 인식에 넘긴다
        if words:
            ps = words
            if len(ps) >= (1 if n == 2 else 3):
                a0, a1 = min(p[1] for p in ps), max(p[1] + p[3] for p in ps)
                xa, xb = min(p[0] for p in ps), max(p[0] + p[2] for p in ps)
                clean = np.full((a1 - a0 + 16, xb - xa + 24), 255, np.uint8)
                for x, y, w, h in ps:
                    clean[y - a0 + 8:y - a0 + 8 + h, x - xa + 12:x - xa + 12 + w] = np.minimum(
                        clean[y - a0 + 8:y - a0 + 8 + h, x - xa + 12:x - xa + 12 + w], g[y:y + h, x:x + w])
                f = 70.0 / max(1, clean.shape[0])
                big = cv2.resize(clean, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
                big = cv2.copyMakeBorder(big, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
                left = xa - 12 - 20 / f
                cuts = syllable_boxes(ps, sp)
                res["lyrics"].append({"system": si, "crop": len(crops), "x": left, "scale": 1 / f, "boxes": [(p + q) // 2 for p, q in cuts],
                                      "cuts": [[int((p - left) * f), int((q - left) * f)] for p, q in cuts]})
                crops.append(big)
    # 빠르기: 첫 단 위의 "= 118"
    for w in join(pieces(b, st[0]["y"][0] - 14 * sp, st[0]["y"][0] - 1.5 * sp, 0, g.shape[1], sp), 1.3 * sp, 0.2 * sp):
        if w[2] - w[0] > 2 * sp and w[3] - w[1] < 3.6 * sp:
            t, _ = reader.read(g[max(0, w[1] - 4):w[3] + 4, max(0, w[0] - 6):w[2] + 6])
            k = re.search(r"=(\d{2,3})(?!\d)", t.replace(" ", ""))
            if k and 30 <= int(k[1]) <= 240:
                res["tempo"] = int(k[1])
    # 제목: 첫 단 위에서 가장 큰 글줄
    ps = [p for p in pieces(b, 1, st[0]["y"][0] - 3 * sp, 0, g.shape[1], sp * 1.6) if p[3] > 1.1 * sp]
    lines = [w for w in join(ps, 2.6 * sp, 0) if w[4] >= 3 and w[2] - w[0] > 4 * sp]
    if lines:
        w = max(lines, key=lambda w: (w[3] - w[1]))
        f = 60.0 / (w[3] - w[1])
        c = cv2.resize(g[max(0, w[1] - 8):w[3] + 8, max(0, w[0] - 8):w[2] + 8], None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        res["title"] = len(crops)
        crops.append(cv2.copyMakeBorder(c, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255))
    return res, [cv2.imencode(".png", c)[1].tobytes() for c in crops]


def staves_in(xml):
    """한 단(시스템)에 오선이 몇 개인지 homr 결과에서 센다."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml)
    return sum(max([int(e.text) for e in p.iter("staves")] or [1]) for p in root.iter("part"))


def notes_of(xml):
    """MusicXML 을 앱이 쓰는 간단한 자료로 바꾼다. 시간 단위는 4분음표 = 1."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml, ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    parts = []
    for part in root.iter("part"):
        div, out, staves = 1, [], 1
        for m in part.iter("measure"):
            q = {"notes": [], "newSystem": any(p.get("new-system") == "yes" for p in m.iter("print"))}
            t = top = last = 0.0
            for e in m:
                if e.tag == "attributes":
                    div = int(e.findtext("divisions") or div)
                    staves = max(staves, int(e.findtext("staves") or 1))
                    if e.find("key") is not None:
                        q["fifths"] = int(e.findtext("key/fifths") or 0)
                    if e.find("time") is not None:
                        q["time"] = [int(e.findtext("time/beats")), int(e.findtext("time/beat-type"))]
                elif e.tag in ("backup", "forward"):
                    d = int(e.findtext("duration")) / div
                    t += -d if e.tag == "backup" else d
                elif e.tag == "note":
                    d = int(e.findtext("duration") or 0) / div
                    chord = e.find("chord") is not None
                    s = last if chord else t
                    n = {"t": round(s, 6), "d": round(d, 6), "staff": int(e.findtext("staff") or 1), "voice": e.findtext("voice") or "1"}
                    p = e.find("pitch")
                    if p is not None:
                        n["p"] = [p.findtext("step"), int(float(p.findtext("alter") or 0)), int(p.findtext("octave"))]
                    ties = [x.get("type") for x in e.iter("tie")]
                    if ties:
                        n["tie"] = ties
                    if e.find("grace") is not None:
                        n["grace"] = True
                    if next(e.iter("arpeggiate"), None) is not None:
                        n["arp"] = True
                    for c in e.iter(ET.Comment):
                        k = re.match(r"\s*imgpos: (-?\d+), (-?\d+)", c.text or "")
                        if k:
                            n["x"], n["y"] = int(k[1]), int(k[2])
                    q["notes"].append(n)
                    if not chord:
                        last = t
                        t += d
                    top = max(top, t)
            q["len"] = round(top, 6)
            out.append(q)
        parts.append({"staves": staves, "measures": out})
    return parts


def refine_x(path, res, parts):
    """homr 가 준 음의 가로 위치는 어림값이다. 음높이로 세로 자리를 알 수 있으므로, 그 높이에서 실제 음표 머리를 찾아 바로잡는다."""
    g = cv2.imread(path, 0)
    if not res["systems"]:
        return
    sp = res["space"]
    b = (g < 150).astype(np.uint8)
    line = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((1, int(sp * 5)), np.uint8))
    c = b.copy()
    c[(line > 0) & ~((np.roll(b, 3, 0) > 0) & (np.roll(b, -3, 0) > 0))] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(sp * 1.05) | 1, int(sp * 0.78) | 1)).astype(np.float32)
    f = cv2.filter2D(c.astype(np.float32), -1, k / k.sum(), borderType=cv2.BORDER_CONSTANT)
    ring = cv2.morphologyEx(k, cv2.MORPH_GRADIENT, np.ones((3, 3)))
    f2 = cv2.filter2D(c.astype(np.float32), -1, ring / max(1, ring.sum()), borderType=cv2.BORDER_CONSTANT)
    base = 0
    for pt in parts:
        s, first = 0, 0
        for mi, m in enumerate(pt["measures"]):
            if m["newSystem"] and mi:
                s, first = s + 1, mi
            if s >= len(res["systems"]):
                break
            q = res["systems"][s]
            bars = [q["x0"] + 5 * sp] + q["bars"]
            i = mi - first
            lo, hi = (bars[i], bars[i + 1]) if i + 1 < len(bars) else (q["x0"], q["x1"])
            for staff in range(1, pt["staves"] + 1):
                ys = q["staves"][base + staff - 1]
                h = (ys[4] - ys[0]) / 8
                bottom = 18 if pt["staves"] == 2 and staff == 2 else 30
                on = {}
                for n in m["notes"]:
                    if "p" in n and "x" in n and n["staff"] == staff and not n.get("grace"):
                        on.setdefault(n["t"], []).append(n)
                items = []
                for t in sorted(on):
                    ns = on[t]
                    x0 = float(min(max(np.median([n["x"] for n in ns]), lo + sp), hi - sp))
                    a, z = int(lo), int(hi)
                    if z - a < 3:
                        items.append((ns, [(x0, 0.0)]))
                        continue
                    tot = np.zeros(z - a)
                    for n in ns:
                        y = int(round(ys[4] - ("CDEFGAB".index(n["p"][0]) + 7 * n["p"][2] - bottom) * h))
                        ff, d = (f2 if n["d"] >= 2 else f), int(round(h))
                        own = ff[max(0, y - 2):y + 3, a:z].max(0)
                        side = np.maximum(ff[max(0, y - d - 1):y - d + 2, a:z].max(0), ff[y + d - 1:y + d + 2, a:z].max(0))
                        tot += own - (0 if n["d"] >= 2 else 0.6 * np.maximum(0, side - own))
                    tot = tot / len(ns)
                    v = tot - 0.03 * np.abs(np.arange(a, z) - x0) / sp
                    c2 = []
                    w = v.copy()
                    for _ in range(12):
                        j = int(w.argmax())
                        if tot[j] < 0.45:
                            break
                        c2.append((float(a + j), float(v[j])))
                        w[max(0, j - int(sp * 0.8)):j + int(sp * 0.8)] = -9
                    items.append((ns, c2 + [(x0, 0.1)]))
                # 왼쪽에서 오른쪽으로 커지는 자리만 고르게 한다
                best = [[(sc, -1) for _, sc in items[0][1]]] if items else []
                for a in range(1, len(items)):
                    row = []
                    for x, sc in items[a][1]:
                        o = [(best[a - 1][j][0] - (0 if x > px + 0.9 * sp else 1.5), j) for j, (px, _) in enumerate(items[a - 1][1])]
                        mx = max(o)
                        row.append((mx[0] + sc, mx[1]))
                    best.append(row)
                if items:
                    j = max(range(len(best[-1])), key=lambda j: best[-1][j][0])
                    for a in range(len(items) - 1, -1, -1):
                        for n in items[a][0]:
                            n["x"] = int(items[a][1][j][0])
                        j = best[a][j][1]
        base += pt["staves"]
