"""Necoco Converter: adds the Necoco body's sliders to every UBE outfit project in a Mod Organizer 2 setup.

Each outfit vertex takes the slider movement of the nearest body vertices (like "Conform" in Outfit Studio).
The originals are never changed. Everything goes into one output mod, rebuilt from scratch on every run.
"""
import os, re, sys, html, struct, shutil, time, configparser, traceback
import numpy as np
from scipy.spatial import cKDTree

VERSION = "1.3"
K = 8            # body vertices blended per outfit vertex
NEAR, FAR = 2.0, 12.0  # full movement within NEAR units of the body, fading to none at FAR
MIN_KNOWN = 0.4  # share of an outfit's sliders that must be body sliders for it to count as a UBE outfit
BODY_SET = "UBE SE 2.0 - Necoco Body"

DEFAULT_INI = r"""[paths]
; Folder that holds your MO2 "mods", "profiles" and "overwrite" folders
mo2_base = C:\Users\PC\Desktop\SkyrimSE Mods
; Name of the mods folder inside mo2_base
mods_folder = skyrimse
; MO2 profile to read the load order from
profile = 05 SK UBE
; Mod the results are written to (it is deleted and rebuilt on every run)
output_mod = Necoco Outfit Conversions

[filters]
; Skip projects whose name contains any of these words (comma separated, any case)
skip_projects = Necoco Body, Necoco Hand, Necoco Feet, Release Body, Release Hands, Release Feet
; Skip every project inside these mods (comma separated, exact mod folder names)
skip_mods =
; Only convert projects whose name contains one of these words (empty = all)
only_projects =
"""

# ---------------------------------------------------------------- nif / osd
def read_nif_shapes(path):
    d = open(path, 'rb').read()
    p = d.index(b'\n') + 1
    p += 4 + 1
    p += 4
    nb, = struct.unpack_from('<I', d, p); p += 4
    p += 4
    for _ in range(3):
        l = d[p]; p += 1 + l
    nt, = struct.unpack_from('<H', d, p); p += 2
    types = []
    for _ in range(nt):
        l, = struct.unpack_from('<I', d, p); p += 4; types.append(d[p:p + l].decode('latin1')); p += l
    bt = struct.unpack_from('<%dH' % nb, d, p); p += 2 * nb
    bs = struct.unpack_from('<%dI' % nb, d, p); p += 4 * nb
    ns, = struct.unpack_from('<I', d, p); p += 8
    strs = []
    for _ in range(ns):
        l, = struct.unpack_from('<I', d, p); p += 4; strs.append(d[p:p + l].decode('latin1')); p += l
    ng, = struct.unpack_from('<I', d, p); p += 4 + 4 * ng
    offs = []
    for i in range(nb):
        offs.append(p); p += bs[i]
    out = {}
    for i in range(nb):
        t = types[bt[i]]
        if t not in ('BSTriShape', 'BSSubIndexTriShape', 'BSDynamicTriShape'):
            continue
        q = offs[i]
        name, = struct.unpack_from('<i', d, q); q += 4
        ne, = struct.unpack_from('<I', d, q); q += 4 + 4 * ne
        q += 8
        tr = np.array(struct.unpack_from('<3f', d, q), np.float64); q += 12
        rot = np.array(struct.unpack_from('<9f', d, q), np.float64).reshape(3, 3); q += 36
        sc, = struct.unpack_from('<f', d, q); q += 4
        q += 4 + 16
        skin, shader, alpha = struct.unpack_from('<3i', d, q); q += 12
        desc, = struct.unpack_from('<Q', d, q); q += 8
        q += 4
        nv, = struct.unpack_from('<H', d, q); q += 2
        dsz, = struct.unpack_from('<I', d, q); q += 4
        cands = []
        if dsz > 0 and nv > 0:
            vs = (desc & 0xF) * 4
            full = bool((desc >> 54) & 1)
            for f in (full, not full):
                try:
                    raw = np.frombuffer(d, np.uint8, nv * vs, q).reshape(nv, vs)
                    cands.append(raw[:, :12].copy().view('<f4').reshape(nv, 3) if f else raw[:, :6].copy().view('<f2').reshape(nv, 3).astype(np.float32))
                except Exception:
                    pass
        if skin >= 0 and types[bt[skin]] in ('NiSkinInstance', 'BSDismemberSkinInstance'):
            try:
                _, part = struct.unpack_from('<ii', d, offs[skin])
                if part >= 0 and types[bt[part]] == 'NiSkinPartition':
                    q3 = offs[part]
                    n, ds, vs = struct.unpack_from('<III', d, q3)
                    if vs and ds:
                        raw = np.frombuffer(d, np.uint8, ds, q3 + 20).reshape(ds // vs, vs)
                        cands.insert(0, raw[:, :12].copy().view('<f4').reshape(-1, 3))
            except Exception:
                pass
        pos = None
        for c in cands:   # first candidate that looks like real positions
            c = c.astype(np.float64)
            if len(c) and np.isfinite(c).all() and np.abs(c).max() < 1e5:
                pos = c; break
        if pos is None and cands:   # keep what is readable, park broken vertices far away
            c = cands[0].astype(np.float64)
            bad = ~np.isfinite(c).all(1) | (np.abs(np.nan_to_num(c)).max(1) >= 1e5)
            c[bad] = 1e6
            pos = c
        if pos is not None and name >= 0:
            out[strs[name].lower()] = dict(pos=pos, tr=tr, rot=rot, scale=sc)
    return out

OSD_DT = np.dtype([('i', '<u2'), ('v', '<f4', 3)])

def read_osd(path):
    d = open(path, 'rb').read()
    n, = struct.unpack_from('<I', d, 8); q = 12; out = {}
    for _ in range(n):
        l = d[q]; nm = d[q + 1:q + 1 + l].decode('latin1'); q += 1 + l
        c, = struct.unpack_from('<H', d, q); q += 2
        a = np.frombuffer(d, OSD_DT, c, q); q += 14 * c
        out[nm] = (a['i'].astype(np.int64), a['v'].astype(np.float64))
    return d[:8], out

def write_osd(path, hdr, recs):
    b = bytearray(hdr) + struct.pack('<I', len(recs))
    for nm, (idx, v) in recs.items():
        e = nm.encode('latin1')
        b += bytes([len(e)]) + e + struct.pack('<H', len(idx))
        a = np.zeros(len(idx), OSD_DT); a['i'] = idx; a['v'] = v; b += a.tobytes()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'wb').write(bytes(b))

# ---------------------------------------------------------------- MO2 virtual folder
class VFS:
    """Winning copy of every BodySlide file, following the profile's load order."""
    def __init__(self, base, mods_folder, profile, exclude, skip_mods):
        self.files = {}   # lower relative path -> (real path, mod name)
        mods_dir = os.path.join(base, mods_folder)
        lines = open(os.path.join(base, 'profiles', profile, 'modlist.txt'), encoding='utf-8', errors='replace').read().splitlines()
        enabled = [l[1:] for l in lines if l.startswith('+')]
        order = list(reversed(enabled))          # lowest priority first
        roots = [(m, os.path.join(mods_dir, m)) for m in order if m != exclude]
        roots.append(('overwrite', os.path.join(base, 'overwrite')))
        self.skip_mods = {m.lower() for m in skip_mods}
        for mod, root in roots:
            ct = None
            if os.path.isdir(root):
                for e in os.listdir(root):
                    if e.lower() == 'calientetools':
                        ct = os.path.join(root, e)
            if not ct:
                continue
            for dp, _, fs in os.walk(ct):
                for f in fs:
                    full = os.path.join(dp, f)
                    rel = os.path.relpath(full, root).replace('\\', '/')
                    self.files[rel.lower()] = (full, mod, rel)

    def get(self, rel):
        return self.files.get(rel.replace('\\', '/').lower())

    def addon_sliders(self):
        """Slider names that BodySlide add-on projects already give to each base project."""
        out = {}
        for real, mod, rel in self.slider_sets():
            try:
                t = open(real, encoding='utf-8-sig', errors='replace').read()
            except Exception:
                continue
            if '<SliderSetAddOn' not in t:
                continue
            for m in re.finditer(r'<SliderSetAddOn [^>]*>(.*?)</SliderSetAddOn>', t, re.S):
                b = re.search(r'<BaseProject [^>]*ProjectName="([^"]*)"', m.group(1))
                if b:
                    out.setdefault(html.unescape(b.group(1)), set()).update(re.findall(r'<Slider name="([^"]*)"', m.group(1)))
        return out

    def slider_sets(self):
        for k, v in sorted(self.files.items()):
            if k.startswith('calientetools/bodyslide/slidersets/') and k.endswith('.osp'):
                yield v

def data_path(folder, fname):
    return 'CalienteTools/BodySlide/ShapeData/%s/%s' % (folder, fname)

# ---------------------------------------------------------------- slider sets
SET_RE = re.compile(r'<SliderSet name="([^"]*)">.*?</SliderSet>', re.S)
SLIDER_RE = re.compile(r'<Slider name="([^"]*)"[^>]*>.*?</Slider>', re.S)

def tag(block, name):
    m = re.search(r'<%s[^>]*>([^<]*)</%s>' % (name, name), block)
    return html.unescape(m.group(1)) if m else None

def load_body(vfs):
    osp = vfs.get('CalienteTools/BodySlide/SliderSets/%s.osp' % BODY_SET)
    if not osp:
        raise SystemExit('Could not find "%s.osp". Is "Necoco Body for UBE" enabled in this profile?' % BODY_SET)
    txt = open(osp[0], encoding='utf-8-sig').read()
    folder = tag(txt, 'DataFolder'); src = tag(txt, 'SourceFile')
    nif = vfs.get(data_path(folder, src))
    shapes = read_nif_shapes(nif[0])
    pos = shapes['baseshape']['pos']
    cache = {}; sliders = []
    for m in SLIDER_RE.finditer(txt):
        block = m.group(0); head = re.match(r'<Slider [^>]*>', block).group(0)
        if 'zap="true"' in head or 'uv="true"' in head:
            continue
        D = np.zeros_like(pos)
        for f, rec in re.findall(r'local="true">([^<\\]+)\\([^<]+)</Data>', block):
            f = html.unescape(f)
            if f not in cache:
                hit = vfs.get(data_path(folder, f))
                cache[f] = read_osd(hit[0])[1] if hit else {}
            r = cache[f].get(html.unescape(rec))
            if r is not None:
                D[r[0]] += r[1]
        sliders.append((m.group(1), head, D))
    hdr = read_osd(vfs.get(data_path(folder, [f for f in cache][0]))[0])[0]
    return pos, cKDTree(pos), sliders, hdr

def safe_name(s):
    return re.sub(r'[<>:"/\\|?*]', '_', s)

def convert_set(block, setname, body, vfs, log, addons={}):
    pos, tree, bsl, hdr = body
    folder = tag(block, 'DataFolder'); src = tag(block, 'SourceFile')
    have = {m.group(1) for m in SLIDER_RE.finditer(block)} | addons.get(setname, set())
    known = {n for n, _, _ in bsl}
    if len(have) < 15:
        return None, 'too few sliders'
    share = len(have & known) / len(have)
    if share < MIN_KNOWN:
        return None, 'not a UBE outfit (%d%% UBE sliders)' % (share * 100)
    todo = [s for s in bsl if s[0] not in have]
    if not todo:
        return None, 'already has every Necoco slider'
    nif = vfs.get(data_path(folder or '', src or ''))
    if not nif:
        return None, 'source nif not found'
    nshapes = read_nif_shapes(nif[0])
    shapes = []
    for m in re.finditer(r'<Shape target="([^"]*)"[^>]*>([^<]*)</Shape>', block):
        s = nshapes.get(html.unescape(m.group(2)).lower())
        if s is not None:
            shapes.append((m.group(1), s))
    if not shapes:
        return None, 'no readable shapes in the nif'
    weights = []
    for tgt, s in shapes:
        rot = s['rot'] if np.isfinite(s['rot']).all() and abs(np.linalg.det(s['rot'])) > 1e-6 else np.eye(3)
        scale = s['scale'] if np.isfinite(s['scale']) and s['scale'] > 1e-6 else 1.0
        tr = s['tr'] if np.isfinite(s['tr']).all() else np.zeros(3)
        world = (s['pos'] * scale) @ rot.T + tr
        d, i = tree.query(world, k=K)
        d = np.maximum(d, 1e-4); w = 1 / d ** 2; w /= w.sum(1, keepdims=True)
        w *= np.clip((FAR - d[:, 0]) / (FAR - NEAR), 0, 1)[:, None]
        back = rot / scale   # world movement -> shape space
        weights.append((tgt, i, w, back))
    osd_name = 'Necoco - %s.osd' % safe_name(setname)
    recs = {}; blocks = []
    for name, head, D in todo:
        lines = []
        for tgt, i, w, back in weights:
            diff = (D[i] * w[..., None]).sum(1) @ back
            nz = np.nonzero(np.abs(diff).max(1) > 1e-5)[0]
            if not len(nz):
                continue
            rn = html.unescape(tgt) + html.unescape(name)
            if len(rn.encode('latin1', 'replace')) > 250:
                rn = rn[:200] + '_%08x' % (hash(rn) & 0xffffffff)
            recs[rn] = (nz, diff[nz])
            lines.append('            <Data name="%s" target="%s" local="true">%s\\%s</Data>\n'
                         % (html.escape(rn, True), tgt, html.escape(osd_name, False), html.escape(rn, False)))
        if lines:
            blocks.append('        ' + head + '\n' + ''.join(lines) + '        </Slider>\n')
    if not blocks:
        return None, 'no Necoco slider reaches this outfit'
    i = block.rindex('</SliderSet>')
    j = block.rindex('\n', 0, i) + 1
    new = block[:j] + ''.join(blocks) + block[j:]
    folders = {folder} | {html.unescape(f) for f in re.findall(r'<Shape [^>]*DataFolder="([^"]*)"', block)}
    return (new, recs, hdr, folders, osd_name), '+%d sliders' % len(blocks)

# ---------------------------------------------------------------- main
def main():
    here = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, 'frozen', False) else __file__))
    ini = os.path.join(here, 'necoco_converter.ini')
    if not os.path.exists(ini):
        open(ini, 'w', encoding='utf-8').write(DEFAULT_INI)
        print('Created %s\nCheck the paths in it, then run me again.' % ini)
        return
    cfg = configparser.ConfigParser(); cfg.read(ini, encoding='utf-8')
    P = cfg['paths']; F = cfg['filters']
    split = lambda s: [x.strip() for x in (s or '').split(',') if x.strip()]
    skip_p = [x.lower() for x in split(F.get('skip_projects'))]
    only_p = [x.lower() for x in split(F.get('only_projects'))]
    skip_m = split(F.get('skip_mods'))
    base = P['mo2_base']
    out_root = os.path.join(base, P['mods_folder'], P['output_mod'])
    outmod = os.path.basename(os.path.normpath(out_root))

    print('Necoco Converter %s' % VERSION)
    print('Reading the load order of profile "%s"...' % P['profile'])
    vfs = VFS(base, P['mods_folder'], P['profile'], outmod, skip_m)
    print('Loading the Necoco body...')
    body = load_body(vfs)
    print('Body: %d sliders\n' % len(body[2]))

    addons = vfs.addon_sliders()
    if addons:
        print('Add-on projects found for %d base projects (their sliders are left alone)\n' % len(addons))
    if os.path.isdir(out_root):
        shutil.rmtree(out_root)
    logf = open(os.path.join(here, 'necoco_converter.log'), 'w', encoding='utf-8')
    def log(s):
        print(s); logf.write(s + '\n')
    done = skipped = failed = 0; t0 = time.time(); converted = []
    for real, mod, rel in vfs.slider_sets():
        if mod.lower() in vfs.skip_mods:
            continue
        try:
            full = open(real, encoding='utf-8-sig').read()
        except Exception as e:
            log('[fail] %s: %s' % (rel, e)); failed += 1; continue
        out = full; changed = False; writes = []
        for m in list(SET_RE.finditer(full)):
            setname = html.unescape(m.group(1)); low = setname.lower()
            if any(s in low for s in skip_p) or (only_p and not any(s in low for s in only_p)):
                continue
            try:
                res, why = convert_set(m.group(0), setname, body, vfs, log, addons)
            except Exception as e:
                log('[fail] %s (%s): %s' % (setname, mod, e)); failed += 1; continue
            if res is None:
                skipped += 1; logf.write('[skip] %s (%s): %s\n' % (setname, mod, why)); continue
            new, recs, hdr, folders, osd_name = res
            out = out.replace(m.group(0), new, 1); changed = True
            for f in folders:
                writes.append((os.path.join(out_root, data_path(f, osd_name)), hdr, recs))
            done += 1; converted.append(setname)
            log('[ok]   %s (%s): %s' % (setname, mod, why))
        if changed:
            dst = os.path.join(out_root, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, 'w', encoding='utf-8', newline='').write(out)
            for p, hdr, recs in writes:
                write_osd(p, hdr, recs)
    if converted:   # a BodySlide group so the converted projects are easy to find and batch build
        gx = '<?xml version="1.0" encoding="UTF-8"?>\n<SliderGroups>\n    <Group name="Necoco Converted">\n'
        gx += ''.join('        <Member name="%s"/>\n' % html.escape(n, True) for n in sorted(set(converted)))
        gx += '    </Group>\n</SliderGroups>\n'
        gp = os.path.join(out_root, 'CalienteTools', 'BodySlide', 'SliderGroups', 'Necoco Converted.xml')
        os.makedirs(os.path.dirname(gp), exist_ok=True)
        open(gp, 'w', encoding='utf-8').write(gx)
    log('\nDone in %.0f s: %d converted, %d skipped, %d failed.' % (time.time() - t0, done, skipped, failed))
    log('Output mod: %s' % out_root)
    log('Next: refresh MO2 (F5), enable "%s" at the BOTTOM of the left pane, then BodySlide Batch Build with Build Morphs, then PGPatcher.' % outmod)
    logf.close()

if __name__ == '__main__':
    try:
        main()
    except SystemExit as e:
        if e.code: print(e.code)
    except Exception:
        traceback.print_exc()
    if getattr(sys, 'frozen', False):
        input('\nPress Enter to close...')
