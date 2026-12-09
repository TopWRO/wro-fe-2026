#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""场地蓝/橙线排除标定工具（不动电机，只读照片）。

现场拍的蓝线、橙线照片放进文件夹，本工具找出照片里的线条像素，算出线的
HSV 颜色范围，写入同目录的 floor_lines.json。pillar_color_processor.py
（Recording N3、V05 的 ai_run 换色、处理器自带预览）启动时读取这个文件：
一个红/绿检测区域如果大部分像素是线的颜色，就整块丢掉，不再被换色。
没有 floor_lines.json 或 enabled=false 时，换色行为与原来完全相同。

在 Pi 上的步骤（目录：/home/pi/Top WRO FE 2026/recording_color_swap）：

 1. 拍照（只开摄像头，需要桌面/VNC）。车放在线旁边，镜头对着线，按 S 保存，Q 退出：
      /home/pi/env/bin/python pillar_color_processor.py --no-floor-lines --output-dir floor_line_photos/orange
      /home/pi/env/bin/python pillar_color_processor.py --no-floor-lines --output-dir floor_line_photos/blue
    每种线拍 10~20 张：远近、左右、转角处、不同灯光各几张。
    蓝线和橙线挨在一起、同在一张照片里没关系：orange*/ 文件夹只找橙色细长线条，
    blue*/ 只找蓝色；其他名字的文件夹（如 lines/）同时找两种线，所以也可以只拍一次：
      /home/pi/env/bin/python pillar_color_processor.py --no-floor-lines --output-dir floor_line_photos/lines
    画面里有柱子也没关系，工具只取贴在白色地垫上的细长线条。
    也可以把别处拍的 320x240 照片直接放进这些文件夹。

 2. 标定并自检：
      /home/pi/env/bin/python floor_line_tool.py calibrate
    会打印每张照片找到的线像素、算出的颜色范围，并用仓库里已标注的现场柱子照片
    对比"排除前/后"的换色结果；同时生成 floor_line_photos/calibration_sheet.png：
    每行依次是 原图(紫色=找到的线) | 排除前换色 | 排除后换色。

 3. 实时检查（只开摄像头）：
      /home/pi/env/bin/python pillar_color_processor.py
    启动时会打印 "Floor-line exclusion ..."；对着线看橙线是否还被涂成绿色。

 其他：
      /home/pi/env/bin/python floor_line_tool.py status    # 查看当前设置
      /home/pi/env/bin/python floor_line_tool.py disable   # 临时关闭（文件保留）
      /home/pi/env/bin/python floor_line_tool.py enable    # 重新打开
      /home/pi/env/bin/python floor_line_tool.py check     # 只重跑自检
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pillar_color_processor as pcp  # noqa: E402

REPO = HERE.parent
DEFAULT_PHOTOS = HERE / 'floor_line_photos'
LINES_FILE = pcp.FLOOR_LINES_PATH

# Hue families (OpenCV 0..179) used only to find line pixels in the photos.
FAMILIES = {'orange': (3, 30), 'blue': (90, 140)}
FIND_S_MIN, FIND_V_MIN = 70, 40
MIN_LINE_PIXELS = 60      # per component
MIN_ELONGATION = 3.5      # long side / short side of the rotated box
MIN_LINE_LENGTH = 40      # px, long side
MAT_S_MAX, MAT_V_MIN = 60, 110   # white mat around the line
MIN_MAT_RING = 0.6               # share of a 3 px ring around the line that must be mat
MIN_LINE_SHARE = 0.5      # runtime: drop a region when >= this share is line color
HUE_PERCENTILES = (2.5, 97.5)
SV_FLOOR_CAP = (80, 70)    # S/V lower bounds never stricter than this

# Labeled pillar photos used by the self-check (raw frames only).
CHECK_SETS = [
    ('Temp_test_01/bidirectional_area_model/captures_bidirectional_320x240_xianchang_red_regular', 'red', False),
    ('Temp_test_01/bidirectional_area_model/captures_bidirectional_320x240_xianchang_red_short', 'red', True),
    ('Temp_test_01/bidirectional_area_model/captures_bidirectional_320x240_xianchang_red_tall', 'red', True),
    ('Temp_test_01/bidirectional_area_model/captures_bidirectional_320x240_xianchang_green_regular', 'green', False),
    ('Temp_test_01/bidirectional_area_model/captures_bidirectional_320x240_xianchang_green_tall', 'green', True),
    ('Temp_test_01/bidirectional_area_model/captures_bidirectional_320x240_red_mid', 'red', False),
    ('Temp_test_01/bidirectional_area_model/captures_bidirectional_320x240_red_short', 'red', True),
    ('Temp_test_01/bidirectional_area_model/captures_bidirectional_320x240_red_tall', 'red', True),
    ('Temp_test_01/bidirectional_area_model/captures_bidirectional_320x240_green_mid', 'green', False),
    ('Temp_test_01/bidirectional_area_model/captures_bidirectional_320x240_green_short', 'green', True),
    ('Temp_test_01/bidirectional_area_model/captures_bidirectional_320x240_green_tall', 'green', True),
]
SKIP_SUFFIXES = ('_converted', '_debug', '_mask', '_red_mask', '_green_mask')


def photo_files(folder):
    files = sorted(p for p in folder.iterdir()
                   if p.suffix.lower() in ('.png', '.jpg', '.jpeg') and p.stat().st_size > 0)
    raw = [p for p in files if p.stem.endswith('_raw')]
    return raw if raw else [p for p in files if not p.stem.endswith(SKIP_SUFFIXES)]


def read_rgb(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        return None
    if bgr.shape[:2] != (240, 320):
        bgr = cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def find_line_pixels(rgb, family):
    """Boolean mask of long, thin components in the given hue family lying on the white mat."""
    lo, hi = FAMILIES[family]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    cand = cv2.inRange(hsv, (lo, FIND_S_MIN, FIND_V_MIN), (hi, 255, 255))
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mat = (hsv[:, :, 1] < MAT_S_MAX) & (hsv[:, :, 2] > MAT_V_MIN)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    keep = np.zeros(cand.shape, bool)
    ring_kernel = np.ones((7, 7), np.uint8)
    for i in range(1, n):
        if stats[i][4] < MIN_LINE_PIXELS:
            continue
        component = labels == i
        pts = np.column_stack(np.nonzero(component))[:, ::-1].astype(np.float32)
        (_, _), (w, h), _ = cv2.minAreaRect(pts)
        long_side, short_side = max(w, h), max(1.0, min(w, h))
        if long_side < MIN_LINE_LENGTH or long_side / short_side < MIN_ELONGATION:
            continue
        # Tape lies on the white mat; the dark wall band is also long and thin but is not.
        ring = cv2.dilate(component.astype(np.uint8), ring_kernel).astype(bool) & ~component
        if ring.any() and mat[ring].mean() >= MIN_MAT_RING:
            keep |= component
    return keep, hsv


def families_of(folder_name):
    """orange*/ or blue*/ -> that line only; any other folder -> look for every line color."""
    for family in FAMILIES:
        if folder_name.lower().startswith(family):
            return [family]
    return list(FAMILIES)


def calibrate(args):
    photos = Path(args.photos).expanduser()
    if not photos.is_dir():
        sys.exit('找不到照片文件夹 {}（先按说明拍照，见本文件开头）'.format(photos))
    samples = {family: {'hsv': [], 'photos': 0, 'empty': []} for family in FAMILIES}
    sheet = {}
    for folder in sorted(p for p in photos.iterdir() if p.is_dir()):
        families = families_of(folder.name)
        files = photo_files(folder)
        print('\n{}：{} 张照片，找 {}'.format(folder.name, len(files), ' + '.join(families)))
        for f in files:
            rgb = read_rgb(f)
            if rgb is None:
                print('  读不出：', f.name)
                continue
            found = []
            for family in families:
                keep, hsv = find_line_pixels(rgb, family)
                count = int(keep.sum())
                entry = samples[family]
                if count == 0:
                    entry['empty'].append(f.name)
                    found.append('{} 没找到'.format(family))
                    continue
                entry['photos'] += 1
                entry['hsv'].append(hsv[keep])
                row = sheet.setdefault(str(f), [f, rgb, np.zeros(keep.shape, bool)])
                row[2] |= keep
                found.append('{} {}'.format(family, count))
            print('  {:<45s} {}'.format(f.name[-45:], '，'.join(found)))
    samples = {k: v for k, v in samples.items() if v['photos'] or v['empty']}
    lines = {}
    for family, entry in samples.items():
        if not entry['hsv']:
            print('\n[{}] 没有任何照片找到线，未写入。'.format(family))
            continue
        px = np.concatenate(entry['hsv']).astype(int)
        h, s, v = px[:, 0], px[:, 1], px[:, 2]
        # Central 95% of line pixels: the runtime rule needs a majority of a
        # region inside the range, so the blended line edges can stay out.
        h_lo = max(0, int(np.floor(np.percentile(h, HUE_PERCENTILES[0]))) - 1)
        h_hi = min(179, int(np.ceil(np.percentile(h, HUE_PERCENTILES[1]))) + 1)
        # Hue separates tape from pillars; keep S/V floors loose so a darker
        # (shadowed, far or differently exposed) line still matches.
        s_min = int(np.clip(np.percentile(s, 2.5) - 25, 40, SV_FLOOR_CAP[0]))
        v_min = int(np.clip(np.percentile(v, 2.5) - 25, 30, SV_FLOOR_CAP[1]))
        lines[family] = {
            'hsv_min': [h_lo, s_min, v_min], 'hsv_max': [h_hi, 255, 255],
            'photos_used': entry['photos'], 'photos_without_line': entry['empty'],
            'line_pixels': int(len(px)),
            'hue_percentiles_1_50_99': [float(np.percentile(h, q)) for q in (1, 50, 99)],
        }
        print('\n[{}] 颜色范围 H {}-{}  S>={}  V>={}  （{} 张照片，{} 个像素；色相中位数 {:.0f}）'.format(
            family, h_lo, h_hi, s_min, v_min, entry['photos'], len(px), np.median(h)))
    if not lines:
        sys.exit('\n没有可用的线照片，floor_lines.json 未改动。')
    red_overlap = red_pillar_overlap(lines)
    if red_overlap is not None:
        print('\n现场红柱像素落在线颜色范围内的比例：{:.1%}（只有一块区域里线颜色占 {:.0%} 以上才会被丢掉，'
              '所以零星像素不影响柱子）'.format(red_overlap, MIN_LINE_SHARE))
    old = None
    if LINES_FILE.exists():
        old = LINES_FILE.read_text(encoding='utf-8')
        LINES_FILE.with_suffix('.json.bak').write_text(old, encoding='utf-8')
    data = {
        'version': 1, 'enabled': True,
        'created': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'photos_dir': str(photos), 'min_line_share': MIN_LINE_SHARE,
        'note': 'Written by floor_line_tool.py. A red/green region whose pixels are mostly '
                'inside one of these HSV ranges is dropped before color swapping.',
        'lines': lines,
    }
    LINES_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('\n已写入 {}{}'.format(LINES_FILE, '（旧文件备份为 floor_lines.json.bak）' if old else ''))
    floor_lines = pcp.load_floor_lines(LINES_FILE, quiet=True)
    write_sheet(photos / 'calibration_sheet.png', list(sheet.values()), floor_lines)
    if not args.no_check:
        run_check(floor_lines)


def red_pillar_overlap(lines):
    """Share of venue red-pillar pixels whose color falls inside any line range."""
    folders = [REPO / d for d, color, _ in CHECK_SETS if color == 'red' and 'xianchang' in d]
    files = [f for d in folders if d.is_dir() for f in photo_files(d)]
    if not files:
        return None
    ranges = [(tuple(l['hsv_min']), tuple(l['hsv_max'])) for l in lines.values()]
    inside = total = 0
    for f in files[::3]:
        rgb = read_rgb(f)
        if rgb is None:
            continue
        pcp.process_frame(rgb)
        red = pcp.process_frame.last_color_masks['red'] != 0
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        m = np.zeros(red.shape, np.uint8)
        for lo, hi in ranges:
            m |= cv2.inRange(hsv, lo, hi)
        inside += int(np.count_nonzero(m[red]))
        total += int(red.sum())
    return inside / total if total else None


def write_sheet(path, rows, floor_lines):
    """Each row: raw with found line in magenta | swap without lines | swap with lines."""
    if not rows:
        return
    tiles = []
    for f, rgb, keep in rows[:24]:
        marked = rgb.copy()
        marked[keep] = (255, 0, 255)
        before, _, _ = pcp.process_frame(rgb)
        after, _, _ = pcp.process_frame(rgb, floor_lines=floor_lines)
        row = np.hstack([cv2.resize(x, (213, 160)) for x in (marked, before, after)])
        cv2.putText(row, f.name[-30:], (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        tiles.append(row)
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print('对比图：{}（每行：原图+紫色线 | 排除前 | 排除后）'.format(path))


def swapped(detections, color):
    return any(d['metrics']['source_color'] == color and d['metrics']['changed_pixels'] > 0
               for d in detections)


def run_check(floor_lines):
    """Replay labeled pillar photos without and with floor-line exclusion."""
    if not floor_lines:
        print('\n自检跳过：floor_lines.json 不存在或已关闭。')
        return
    print('\n自检：已标注柱子照片，单帧换色是否正确（排除前 → 排除后）')
    total_before = total_after = total = 0
    changed = []
    for rel, color, special in CHECK_SETS:
        folder = REPO / rel
        if not folder.is_dir():
            continue
        files = photo_files(folder)
        good_before = good_after = n = 0
        for f in files:
            rgb = read_rgb(f)
            if rgb is None:
                continue
            _, _, ds0 = pcp.process_frame(rgb)
            _, _, ds1 = pcp.process_frame(rgb, floor_lines=floor_lines)
            ok0 = swapped(ds0, color) == special
            ok1 = swapped(ds1, color) == special
            good_before += ok0
            good_after += ok1
            n += 1
            if ok0 != ok1:
                changed.append(('变好' if ok1 else '变差', f.name, rel.split('/')[-1]))
        if n:
            print('  {:<55s} {:>3d}/{:<3d} → {:>3d}/{:<3d}'.format(rel.split('/')[-1], good_before, n, good_after, n))
            total_before += good_before
            total_after += good_after
            total += n
    if not total:
        print('  仓库里没有找到已标注的柱子照片，跳过。')
        return
    print('  合计 {}/{} → {}/{}'.format(total_before, total, total_after, total))
    worse = [c for c in changed if c[0] == '变差']
    for kind, name, folder in changed[:30]:
        print('    {} {} ({})'.format(kind, name, folder))
    if worse:
        print('\n注意：有 {} 张柱子照片在排除后变差。看一下上面的列表和对比图；'
              '如果不能接受，运行 floor_line_tool.py disable 关闭。'.format(len(worse)))
    else:
        print('\n没有柱子照片因为排除线而变差。')


def set_enabled(value):
    if not LINES_FILE.exists():
        sys.exit('还没有 floor_lines.json，先运行 calibrate。')
    data = json.loads(LINES_FILE.read_text(encoding='utf-8'))
    data['enabled'] = value
    LINES_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('floor_lines.json enabled = {}（重新启动 V05 / 录制 / 预览后生效）'.format(value))


def status():
    if not LINES_FILE.exists():
        print('没有 floor_lines.json：线排除关闭，换色与原来相同。')
        return
    data = json.loads(LINES_FILE.read_text(encoding='utf-8'))
    print('{}  enabled={}  created={}'.format(LINES_FILE, data.get('enabled'), data.get('created')))
    for name, line in (data.get('lines') or {}).items():
        print('  {}: HSV {} - {}，{} 张照片'.format(name, line['hsv_min'], line['hsv_max'], line.get('photos_used')))


def main():
    parser = argparse.ArgumentParser(description='Calibrate floor-line exclusion for the pillar color swap.')
    sub = parser.add_subparsers(dest='command', required=True)
    cal = sub.add_parser('calibrate', help='photos -> floor_lines.json, then self-check')
    cal.add_argument('--photos', default=str(DEFAULT_PHOTOS), help='folder with orange*/ and blue*/ subfolders')
    cal.add_argument('--no-check', action='store_true', help='skip the pillar self-check')
    sub.add_parser('check', help='rerun the pillar self-check with the current file')
    sub.add_parser('status')
    sub.add_parser('enable')
    sub.add_parser('disable')
    args = parser.parse_args()
    if args.command == 'calibrate':
        calibrate(args)
    elif args.command == 'check':
        run_check(pcp.load_floor_lines(LINES_FILE, quiet=True))
    elif args.command == 'status':
        status()
    else:
        set_enabled(args.command == 'enable')


if __name__ == '__main__':
    main()
