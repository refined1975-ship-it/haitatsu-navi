#!/usr/bin/env python3
"""配達ナビ：くっきり写真を作る道具（Macで使う）

使い方:
  python3 kukkiri.py haitatsu-2026-12-19.json
→ 同じフォルダに haitatsu-photos.json ができる。AirDropでiPhoneに送り、配達ナビの「設定」→「読み込む」で選ぶ。
  python3 kukkiri.py haitatsu-2026-12-19.json --repo
→ このリポジトリの sharp/ に写真を置く。git push すると、配達ナビが自動で取ってくる（写真は公開になる）。

家のまわり（約120m）の国土地理院の航空写真を、AI（Real-ESRGAN）でくっきりさせる。
写真はこのMacとiPhoneの中だけに置かれ、ネットには上げない。
初回だけ、AIのデータ（約64MB）をダウンロードする。
"""
import sys, os, json, math, io, base64, time, urllib.request
import numpy as np
from PIL import Image
import torch, torch.nn as nn, torch.nn.functional as F

Z = 18             # 国土地理院の航空写真の一番細かい段
AROUND_M = 120     # 家のまわり何mまで作るか
OUT_PX = 512       # できあがりの1マスの大きさ（元の2倍）
PAD = 16           # マスのつなぎ目が目立たないように、まわりを少し含めて処理する
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, 'RealESRGAN_x4plus.pth')
MODEL_URL = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth'
CACHE = os.path.join(HERE, 'tile-cache')

# ---------- AI（Real-ESRGAN x4plus） ----------
class RDB(nn.Module):
    def __init__(s, nf=64, gc=32):
        super().__init__()
        s.conv1 = nn.Conv2d(nf, gc, 3, 1, 1); s.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        s.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1); s.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        s.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1); s.l = nn.LeakyReLU(0.2, True)
    def forward(s, x):
        x1 = s.l(s.conv1(x)); x2 = s.l(s.conv2(torch.cat((x, x1), 1)))
        x3 = s.l(s.conv3(torch.cat((x, x1, x2), 1))); x4 = s.l(s.conv4(torch.cat((x, x1, x2, x3), 1)))
        return s.conv5(torch.cat((x, x1, x2, x3, x4), 1)) * 0.2 + x
class RRDB(nn.Module):
    def __init__(s, nf=64, gc=32):
        super().__init__(); s.rdb1 = RDB(nf, gc); s.rdb2 = RDB(nf, gc); s.rdb3 = RDB(nf, gc)
    def forward(s, x): return s.rdb3(s.rdb2(s.rdb1(x))) * 0.2 + x
class RRDBNet(nn.Module):
    def __init__(s, nf=64, nb=23, gc=32):
        super().__init__()
        s.conv_first = nn.Conv2d(3, nf, 3, 1, 1); s.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        s.conv_body = nn.Conv2d(nf, nf, 3, 1, 1); s.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        s.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1); s.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        s.conv_last = nn.Conv2d(nf, 3, 3, 1, 1); s.l = nn.LeakyReLU(0.2, True)
    def forward(s, x):
        f = s.conv_first(x); f = f + s.conv_body(s.body(f))
        f = s.l(s.conv_up1(F.interpolate(f, scale_factor=2, mode='nearest')))
        f = s.l(s.conv_up2(F.interpolate(f, scale_factor=2, mode='nearest')))
        return s.conv_last(s.l(s.conv_hr(f)))

def load_model():
    if not os.path.exists(MODEL):
        print('AIのデータをダウンロード中（初回だけ・約64MB）…')
        urllib.request.urlretrieve(MODEL_URL, MODEL + '.part'); os.replace(MODEL + '.part', MODEL)
    dev = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    net = RRDBNet(); sd = torch.load(MODEL, map_location='cpu')
    net.load_state_dict(sd.get('params_ema', sd), strict=True)
    return net.eval().to(dev), dev

def enhance(net, dev, img):
    x = torch.from_numpy(np.asarray(img).astype(np.float32) / 255).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad(): y = net(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((y * 255 + .5).astype(np.uint8))

# ---------- 国土地理院の写真 ----------
def tile(x, y):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, f'{x}_{y}.jpg')
    if not os.path.exists(p):
        req = urllib.request.Request(f'https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{Z}/{x}/{y}.jpg',
                                     headers={'User-Agent': 'haitatsu-navi-tool'})
        try:
            with urllib.request.urlopen(req, timeout=30) as r: open(p, 'wb').write(r.read())
        except Exception:
            return None
        time.sleep(0.1)   # 国土地理院のサーバーに負担をかけないよう、少し間をあける
    return Image.open(p).convert('RGB')

def wpx(lat, lng):
    n = 2 ** Z * 256; r = math.radians(lat)
    return (lng + 180) / 360 * n, (1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * n

def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    src = sys.argv[1]
    houses = json.load(open(src, encoding='utf-8')).get('houses', [])
    if not houses: print('家が入っていないファイルです'); sys.exit(1)
    need = set()
    for h in houses:
        cx, cy = wpx(h['lat'], h['lng'])
        mpp = 156543.03 * math.cos(math.radians(h['lat'])) / 2 ** Z   # 1点が何mか
        r = AROUND_M / mpp
        for tx in range(int((cx - r) // 256), int((cx + r) // 256) + 1):
            for ty in range(int((cy - r) // 256), int((cy + r) // 256) + 1):
                need.add((tx, ty))
    print(f'{len(houses)}軒 → 写真 {len(need)}マス')
    net, dev = load_model()
    print(f'計算に使うもの: {dev}')
    out, t0 = {}, time.time()
    for i, (tx, ty) in enumerate(sorted(need), 1):
        # まわり8マスもつないで、つなぎ目の分だけ広く処理してから切り取る
        big = Image.new('RGB', (768, 768))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                t = tile(tx + dx, ty + dy)
                if t: big.paste(t, ((dx + 1) * 256, (dy + 1) * 256))
        if tile(tx, ty) is None: continue
        part = big.crop((256 - PAD, 256 - PAD, 512 + PAD, 512 + PAD))
        up = enhance(net, dev, part)                      # 4倍
        up = up.crop((PAD * 4, PAD * 4, PAD * 4 + 1024, PAD * 4 + 1024)).resize((OUT_PX, OUT_PX), Image.LANCZOS)
        b = io.BytesIO(); up.save(b, 'JPEG', quality=80)
        out[f'{tx}/{ty}'] = 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()
        left = (time.time() - t0) / i * (len(need) - i)
        print(f'\r{i}/{len(need)}マス できた（あと約{int(left // 60)}分{int(left % 60)}秒）   ', end='', flush=True)
    if '--repo' in sys.argv:
        root = os.path.join(HERE, '..', 'sharp')
        old = set(json.load(open(os.path.join(root, 'index.json')))['tiles']) if os.path.exists(os.path.join(root, 'index.json')) else set()
        for k, u in out.items():
            x, y = k.split('/'); os.makedirs(os.path.join(root, str(Z), x), exist_ok=True)
            open(os.path.join(root, str(Z), x, y + '.jpg'), 'wb').write(base64.b64decode(u.split(',', 1)[1]))
        json.dump({'z': Z, 'tiles': sorted(old | set(out))}, open(os.path.join(root, 'index.json'), 'w'), separators=(',', ':'))
        print(f'\nsharp/ に {len(out)}マス置きました。git add sharp && git commit && git push で配達ナビに出ます。')
        return
    dst = os.path.join(os.path.dirname(os.path.abspath(src)), 'haitatsu-photos.json')
    json.dump({'kind': 'haitatsu-photos', 'z': Z, 'tiles': out}, open(dst, 'w'))
    print(f'\nできました: {dst}（{os.path.getsize(dst) / 1024 / 1024:.1f}MB）')
    print('AirDropでiPhoneに送って、配達ナビの「設定」→「読み込む」で選んでください。')

if __name__ == '__main__':
    main()
