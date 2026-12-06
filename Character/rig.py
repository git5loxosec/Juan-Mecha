import json, struct, numpy as np
from scipy.interpolate import PchipInterpolator

SRC = '/mnt/user-data/uploads/john_wick__baba_yaga___rigged___free.glb'


def load_glb(path=SRC):
    f = open(path, 'rb').read()
    jl = struct.unpack('<I', f[12:16])[0]
    j = json.loads(f[20:20 + jl])
    off = 20 + jl
    bl = struct.unpack('<I', f[off:off + 4])[0]
    binc = f[off + 8:off + 8 + bl]
    return j, bytearray(binc)


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(m):
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler(rx=0, ry=0, rz=0):
    return rot('z', rz) @ rot('y', ry) @ rot('x', rx)


def arc(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.999999:
        # 180 deg: any perpendicular axis
        p = np.cross(a, [1, 0, 0])
        if np.linalg.norm(p) < 1e-6:
            p = np.cross(a, [0, 1, 0])
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


class Skeleton:
    def __init__(self):
        self.j, self.bin = load_glb()
        N = self.j['nodes']
        self.N = N
        self.joints = self.j['skins'][0]['joints']
        self.name = {i: N[i]['name'] for i in self.joints}
        self.idx = {}
        for i in self.joints:
            self.idx[N[i]['name'].rsplit('_', 1)[0]] = i
        self.par = {}
        for i, n in enumerate(N):
            for c in n.get('children', []):
                self.par[c] = i
        self.order = sorted(i for i in self.joints if i in self.par and i != 5)
        self.order = [i for i in sorted(self.joints) if i != 5]
        self.Lrest = {i: quat_to_mat(N[i].get('rotation', [0, 0, 0, 1])) for i in self.order}
        self.T = {i: np.array(N[i].get('translation', [0, 0, 0]), float) for i in self.order}
        self.hips = self.idx['Hips']
        self.children = {i: [c for c in N[i].get('children', []) if c in self.joints] for i in self.joints}
        # rest world
        self.Wrest = {}
        self.Prest = {}
        self._fk(self.Lrest, self.T[self.hips], self.Wrest, self.Prest)
        self.fingers = [i for i in self.order if any(k in self.name[i] for k in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'))]

    def _fk(self, L, hipsT, Wm, Wp):
        for i in self.order:
            p = self.par[i]
            if i == self.hips:
                Wm[i] = L[i]
                Wp[i] = hipsT
            else:
                Wm[i] = Wm[p] @ L[i]
                Wp[i] = Wp[p] + Wm[p] @ self.T[i]


class Pose:
    def __init__(self, sk):
        self.sk = sk
        self.L = {i: m.copy() for i, m in sk.Lrest.items()}
        self.hipsT = sk.T[sk.hips].copy()
        self.dirty = True
        self.Wm = {}
        self.Wp = {}

    def fk(self):
        if self.dirty:
            self.sk._fk(self.L, self.hipsT, self.Wm, self.Wp)
            self.dirty = False

    def b(self, name):
        return self.sk.idx[name]

    def wdelta(self, bone, D):
        """Premultiplica un delta de rotacion en ejes de mundo en el hueso (pivote = su articulacion)."""
        i = self.b(bone) if isinstance(bone, str) else bone
        self.fk()
        if i == self.sk.hips:
            self.L[i] = D @ self.L[i]
        else:
            Wpar = self.Wm[self.sk.par[i]]
            self.L[i] = Wpar.T @ D @ Wpar @ self.L[i]
        self.dirty = True

    def rot(self, bone, rx=0, ry=0, rz=0):
        self.wdelta(bone, euler(rx, ry, rz))

    def pos(self, bone):
        self.fk()
        return self.Wp[self.b(bone)]

    def wrot(self, bone):
        self.fk()
        return self.Wm[self.b(bone)]

    def set_hips(self, dx=0, dy=0, dz=0):
        self.hipsT = self.sk.T[self.sk.hips] + np.array([dx, dy, dz])
        self.dirty = True

    def chest_delta(self):
        self.fk()
        s2 = self.b('Spine2')
        return self.Wm[s2] @ self.sk.Wrest[s2].T

    def flat_foot(self, bone, pitch=0, yaw=0):
        """Orienta el pie en mundo = reposo con pitch (+ = puntas abajo)."""
        self.fk()
        i = self.b(bone)
        target = euler(pitch, yaw, 0) @ self.sk.Wrest[i]
        self.wdelta(i, target @ self.Wm[i].T)

    def ik(self, root, mid, end, target, pole_dir):
        sk = self.sk
        r, m, e = self.b(root), self.b(mid), self.b(end)
        l1 = np.linalg.norm(sk.Prest[m] - sk.Prest[r])
        l2 = np.linalg.norm(sk.Prest[e] - sk.Prest[m])
        self.fk()
        S = self.Wp[r].copy()
        d_vec = np.asarray(target, float) - S
        d = np.linalg.norm(d_vec)
        d = np.clip(d, abs(l1 - l2) + 1e-3, (l1 + l2) * 0.999)
        u = unit(d_vec)
        a = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
        h = np.sqrt(max(l1 * l1 - a * a, 0))
        pd = np.asarray(pole_dir, float)
        n = pd - np.dot(pd, u) * u
        n = unit(n)
        E = S + u * a + n * h
        T = S + u * d
        # raiz
        cur = unit(self.Wp[m] - self.Wp[r])
        self.wdelta(r, arc(cur, unit(E - S)))
        self.fk()
        cur = unit(self.Wp[e] - self.Wp[m])
        self.wdelta(m, arc(cur, unit(T - self.Wp[m])))

    def curl(self, side, amount, thumb=0.0):
        """Cierra los dedos. amount en grados para la falange proximal; las siguientes se escalan."""
        pre = 'Left' if side == 'L' else 'Right'
        for f in ('Index', 'Middle', 'Ring', 'Pinky'):
            for k, sc in ((1, 1.0), (2, 1.25), (3, 0.8)):
                i = self.b(f'{pre}Hand{f}{k}')
                self.L[i] = self.L[i] @ rot('x', amount * sc)
        for k, sc in ((1, 0.5), (2, 1.0), (3, 0.8)):
            i = self.b(f'{pre}HandThumb{k}')
            self.L[i] = self.L[i] @ rot('z', (1 if side == 'L' else -1) * thumb * sc)
        self.dirty = True


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def keyfn(keys, periodic=False):
    """keys: lista de (t, vector). Devuelve f(t) con interpolacion PCHIP."""
    ts = np.array([k[0] for k in keys], float)
    vs = np.array([k[1] for k in keys], float)
    if periodic:
        T = ts[-1]
        ts = np.concatenate([ts[:-1] - T, ts, ts[1:] + T])
        vs = np.concatenate([vs[:-1], vs, vs[1:]])
        f = PchipInterpolator(ts, vs, axis=0)
        return lambda t: f(t % T)
    f = PchipInterpolator(ts, vs, axis=0)
    return lambda t: f(np.clip(t, ts[0], ts[-1]))


# ------------------------------------------------------------------ escritura

def write_animations(sk, clips, out_path, fps=30):
    """clips: dict nombre -> (duracion, fn(pose, t)). Añade animaciones al GLB."""
    j = json.loads(json.dumps(sk.j))
    binc = bytearray(sk.bin)

    def add_accessor(arr, typ, comp, minmax=False):
        nonlocal binc
        while len(binc) % 4:
            binc.append(0)
        data = arr.astype('<f4').tobytes()
        bv = {'buffer': 0, 'byteOffset': len(binc), 'byteLength': len(data)}
        binc += data
        j['bufferViews'].append(bv)
        acc = {'bufferView': len(j['bufferViews']) - 1, 'componentType': 5126,
               'count': len(arr), 'type': typ}
        if minmax:
            acc['min'] = [float(arr.min())]
            acc['max'] = [float(arr.max())]
        j['accessors'].append(acc)
        return len(j['accessors']) - 1

    j['animations'] = []
    names_idx = sk.idx
    for name, (dur, fn) in clips.items():
        n = int(round(dur * fps))
        times = np.arange(n + 1) / fps
        times[-1] = dur
        rots = {i: [] for i in sk.order}
        trans = []
        pose = Pose(sk)
        for t in times:
            pose.L = {i: m.copy() for i, m in sk.Lrest.items()}
            pose.hipsT = sk.T[sk.hips].copy()
            pose.dirty = True
            fn(pose, min(t, dur - 1e-6) if t < dur else dur)
            for i in sk.order:
                rots[i].append(mat_to_quat(pose.L[i]))
            trans.append(pose.hipsT.copy())
        # loop perfecto: ultimo cuadro == primero para clips ciclicos se maneja en fn
        tacc = add_accessor(times, 'SCALAR', 1, True)
        samplers, channels = [], []
        for i in sk.order:
            q = np.array(rots[i])
            # continuidad de signo
            for k in range(1, len(q)):
                if np.dot(q[k], q[k - 1]) < 0:
                    q[k] = -q[k]
            rest_q = mat_to_quat(sk.Lrest[i])
            qa = add_accessor(q, 'VEC4', 4)
            samplers.append({'input': tacc, 'output': qa, 'interpolation': 'LINEAR'})
            channels.append({'sampler': len(samplers) - 1, 'target': {'node': i, 'path': 'rotation'}})
        tr = np.array(trans)
        ta = add_accessor(tr, 'VEC3', 3)
        samplers.append({'input': tacc, 'output': ta, 'interpolation': 'LINEAR'})
        channels.append({'sampler': len(samplers) - 1, 'target': {'node': sk.hips, 'path': 'translation'}})
        j['animations'].append({'name': name, 'samplers': samplers, 'channels': channels})

    while len(binc) % 4:
        binc.append(0)
    j['buffers'][0]['byteLength'] = len(binc)
    js = json.dumps(j, separators=(',', ':')).encode()
    while len(js) % 4:
        js += b' '
    total = 12 + 8 + len(js) + 8 + len(binc)
    with open(out_path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, total))
        f.write(struct.pack('<I4s', len(js), b'JSON'))
        f.write(js)
        f.write(struct.pack('<I4s', len(binc), b'BIN\x00'))
        f.write(bytes(binc))
    return j
