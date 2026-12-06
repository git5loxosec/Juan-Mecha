import numpy as np
from rig import *

sk = Skeleton()
REST = {n: sk.Prest[i] for n, i in sk.idx.items() if i in sk.Prest}
ANK_Y = REST['LeftFoot'][1]            # 0.126
ANK_Z = REST['LeftFoot'][2]            # -0.042
HIP_Y = REST['Hips'][1]
S2 = REST['Spine2']
SH = {'L': REST['LeftArm'], 'R': REST['RightArm']}
SIDE = {'L': 1.0, 'R': -1.0}           # +x = izquierda del personaje


def v3(*a):
    return np.array(a, float)


# ------------------------------------------------------------------ piernas
PITCH_KEYS = lambda duty: [(0, -15), (0.15 * duty, 0), (0.7 * duty, 3), (duty, 28),
                           (duty + 0.35 * (1 - duty), 12), (duty + 0.7 * (1 - duty), -6), (1, -15)]


def foot_cycle(p, L, duty, lift, zc, front_bias=0.0):
    """p fase 0..1 -> (z, ay, pitch). Contacto en p=0."""
    zf = zc + L / 2 + front_bias
    zb = zc - L / 2 + front_bias * 0.2
    if p < duty:
        z = zf + (zb - zf) * (p / duty)
        y = 0.0
    else:
        s = (p - duty) / (1 - duty)
        z = zb + (zf - zb) * smooth(s * 1.0)
        y = lift * np.sin(np.pi * min(s * 1.12, 1.0)) ** 1.3 if s < 0.9 else lift * np.sin(np.pi * min(s * 1.12, 1.0)) ** 1.3
    return z, y


def legs_ik(P, feet, hips_pos):
    """feet: {'L':(x,y,z,pitch), 'R':...} posiciones del tobillo en mundo."""
    for s, (n, up, lo, ft) in {'L': ('Left', 'LeftUpLeg', 'LeftLeg', 'LeftFoot'),
                               'R': ('Right', 'RightUpLeg', 'RightLeg', 'RightFoot')}.items():
        x, y, z, pitch = feet[s]
        P.ik(up, lo, ft, v3(x, y, z), v3(0.12 * SIDE[s], 0, 1.0))
        P.flat_foot(ft, pitch)


def locomotion(P, t, T, L, duty, lift, drop, bob, lean, yaw_h, yaw_c, run=False, foot_x=0.11,
               hip_lag=0.0, front_bias=0.0):
    ph = (t / T) % 1.0
    pk = keyfn(PITCH_KEYS(duty), periodic=True)
    if run:
        hy = -drop - bob * np.cos(4 * np.pi * (ph - duty / 2))
    else:
        hy = -drop + bob * np.cos(4 * np.pi * (ph - duty / 2))
    hx = 0.018 * np.cos(2 * np.pi * (ph - duty / 2)) * (1 if not run else 0.6)
    hz = -hip_lag
    P.set_hips(hx, hy, hz)
    # pelvis
    P.rot('Hips', rx=lean * 0.35, ry=-yaw_h * np.cos(2 * np.pi * ph))
    # columna
    for nme in ('Spine', 'Spine1', 'Spine2'):
        P.rot(nme, rx=lean * 0.65 / 3, ry=yaw_c * np.cos(2 * np.pi * ph) / 3 + yaw_h * np.cos(2 * np.pi * ph) / 3)
    total_pitch = lean
    P.rot('Neck', rx=-total_pitch * 0.45)
    P.rot('Head', rx=-total_pitch * 0.45, ry=-yaw_c * 0.4 * np.cos(2 * np.pi * ph))
    hp = P.hipsT
    feet = {}
    for s, off in (('L', 0.0), ('R', 0.5)):
        z, y = foot_cycle((ph + off) % 1.0, L, duty, lift, ANK_Z, front_bias)
        pitch = float(pk((ph + off) % 1.0))
        ay = ANK_Y + y + 0.10 * np.sin(np.radians(max(pitch, 0)))
        feet[s] = (foot_x * SIDE[s], ay, z, pitch)
    legs_ik(P, feet, hp)
    return ph


def arms_swing(P, ph, swing, elbow_up, spread=0.30, drop_y=0.50, hand_curl=18):
    for s, off in (('L', 0.0), ('R', 0.5)):
        pp = (ph + off) % 1.0
        sw = -swing * np.cos(2 * np.pi * pp)      # brazo izq adelante cuando pierna izq atras
        S = P.pos('LeftArm' if s == 'L' else 'RightArm')
        y = -drop_y + elbow_up * (0.18 + 0.12 * np.cos(2 * np.pi * pp + (0 if sw > 0 else 0))) + 0.04 * abs(sw)
        tgt = S + v3(SIDE[s] * (spread - 0.166) , y, sw) + v3(0, 0, 0)
        tgt = S + v3(SIDE[s] * (spread - 0.166 + 0.0), y, sw)
        P.ik('LeftArm' if s == 'L' else 'RightArm', 'LeftForeArm' if s == 'L' else 'RightForeArm',
             'LeftHand' if s == 'L' else 'RightHand', tgt, v3(SIDE[s] * 0.5, -0.15, -1.0))
        P.curl(s, hand_curl)


# ------------------------------------------------------------------ apuntado con pistola
def aim_arms(P, bob=(0, 0, 0), stab=0.85, yaw=0, recoil=0.0, hands_dz=0.0, hy=0.19, spread=0.0):
    base = P.pos('Spine2') - stab * v3(*bob)
    Rz = rot('y', yaw)
    rh = base + Rz @ v3(-0.035 - spread, hy, 0.46 + hands_dz - 0.05 * recoil)
    lh = base + Rz @ v3(0.045 + spread * 0.3, hy - 0.02, 0.40 + hands_dz - 0.04 * recoil)
    P.ik('RightArm', 'RightForeArm', 'RightHand', rh, v3(-0.6, -1.0, -0.3))
    P.ik('LeftArm', 'LeftForeArm', 'LeftHand', lh, v3(0.6, -1.0, -0.3))
    P.curl('R', 42)
    P.curl('L', 38)
    # cabeza hacia el arma
    P.rot('Head', rx=-4 + 3 * recoil, rz=-5)
    return rh, lh


# ------------------------------------------------------------------ CAMINAR / CORRER
def walk(P, t):
    ph = locomotion(P, t, 1.1, L=0.62, duty=0.62, lift=0.09, drop=0.025, bob=0.022, lean=3,
                    yaw_h=5, yaw_c=7)
    arms_swing(P, ph, swing=0.20, elbow_up=0.05, drop_y=0.50)


def run(P, t):
    ph = locomotion(P, t, 0.68, L=0.95, duty=0.34, lift=0.28, drop=0.10, bob=0.04, lean=11,
                    yaw_h=8, yaw_c=14, run=True, foot_x=0.09, front_bias=0.05)
    arms_swing(P, ph, swing=0.30, elbow_up=1.0, spread=0.26, drop_y=0.36, hand_curl=55)


# ------------------------------------------------------------------ con pistola
def walk_aim(P, t):
    T = 1.25
    ph = locomotion(P, t, T, L=0.52, duty=0.64, lift=0.07, drop=0.075, bob=0.014, lean=5,
                    yaw_h=3, yaw_c=-2, foot_x=0.12, front_bias=0.02)
    # torso casi estatico: se cancela el giro de la columna
    bob = P.hipsT - sk.T[sk.hips] - v3(0, -0.075, 0)
    aim_arms(P, bob=bob, stab=0.9)


def run_tac_aim(P, t):
    T = 0.74
    ph = locomotion(P, t, T, L=0.8, duty=0.38, lift=0.2, drop=0.15, bob=0.03, lean=13,
                    yaw_h=4, yaw_c=-2, run=True, foot_x=0.1, front_bias=0.04)
    bob = P.hipsT - sk.T[sk.hips] - v3(0, -0.15, 0)
    aim_arms(P, bob=bob, stab=0.88, hands_dz=0.0, hy=0.17)
    P.rot('Spine2', ry=6)


def aim(P, t, T=3.0):
    w = 2 * np.pi * t / T
    P.set_hips(0, -0.07 + 0.004 * np.sin(w), -0.01)
    P.rot('Hips', rx=3)
    for n in ('Spine', 'Spine1', 'Spine2'):
        P.rot(n, rx=1.4 + 0.5 * np.sin(w), ry=2)
    P.rot('Neck', rx=-3)
    legs_ik(P, {'L': (0.15, ANK_Y, ANK_Z + 0.0, 0), 'R': (-0.12, ANK_Y, ANK_Z - 0.20, 0)}, P.hipsT)
    # bamboleo leve del arma (respiracion)
    aim_arms(P, bob=(0, 0, 0), stab=0.0, hy=0.19 + 0.006 * np.sin(w), hands_dz=0.01 * np.sin(w + 1))


# ------------------------------------------------------------------ SALTO
def jump_state(t):
    """Devuelve (crouch, rise, tuck, arms)."""
    K = [(0.00, 0.0), (0.25, 1.0), (0.38, 0.0)]
    crouch = keyfn([(0, 0), (0.28, 1.0), (0.38, 0.1), (0.42, 0.0), (0.95, 0.0), (1.02, 0.5), (1.12, 1.0), (1.35, 0.2), (1.6, 0.0)])(t)
    air0, air1 = 0.40, 0.95
    if air0 <= t <= air1:
        u = (t - air0) / (air1 - air0)
        rise = 0.42 * 4 * u * (1 - u)
        tuck = np.sin(np.pi * min(max(u * 1.05, 0), 1)) ** 0.8
    else:
        rise, tuck, u = 0.0, 0.0, 0.0
    return float(crouch), float(rise), float(tuck), air0 <= t <= air1


def jump_body(P, t, aiming=False):
    crouch, rise, tuck, air = jump_state(t)
    drop = 0.30 * crouch
    P.set_hips(0, -drop + rise, -0.10 * crouch)
    P.rot('Hips', rx=10 * crouch - 4 * tuck)
    for n in ('Spine', 'Spine1', 'Spine2'):
        P.rot(n, rx=(9 * crouch + 3 * tuck))
    P.rot('Neck', rx=-8 * crouch)
    P.rot('Head', rx=-6 * crouch)
    # pies
    feet = {}
    for s in 'LR':
        fz = ANK_Z + (0.12 if s == 'L' else -0.10) * tuck + 0.02
        fy = ANK_Y + rise * 0.82 + 0.30 * tuck
        pitch = 35 * (1 - tuck) * (1 if air else 0) + 8 * tuck
        feet[s] = (0.12 * SIDE[s], fy, fz, pitch)
    # en el aire sin pitch "negativo" al despegar: punta abajo
    legs_ik(P, feet, P.hipsT)
    return crouch, rise, tuck, air


def jump(P, t):
    crouch, rise, tuck, air = jump_body(P, t)
    # brazos: atras en agachado, arriba al despegar, a los lados en el aire
    arm_up = keyfn([(0, 0), (0.28, -0.6), (0.40, 1.0), (0.7, 0.7), (0.95, 0.5), (1.12, -0.3), (1.35, 0.0), (1.6, 0)])(t)
    for s in 'LR':
        nm = 'Left' if s == 'L' else 'Right'
        S = P.pos(nm + 'Arm')
        tgt = S + v3(SIDE[s] * (0.22 + 0.12 * max(arm_up, 0)), -0.45 + 0.75 * arm_up, 0.05 + 0.25 * arm_up - 0.25 * (-min(arm_up, 0)) * -1)
        if arm_up < 0:
            tgt = S + v3(SIDE[s] * 0.18, -0.42 + 0.1 * arm_up, 0.35 * arm_up)
        P.ik(nm + 'Arm', nm + 'ForeArm', nm + 'Hand', tgt, v3(SIDE[s] * 0.6, -0.3, -1.0))
        P.curl(s, 20)


def jump_shoot(P, t):
    crouch, rise, tuck, air = jump_body(P, t)
    # disparos: dos en el aire
    def kick(t0):
        d = t - t0
        return float(np.exp(-d * 18) * (d > 0)) if d < 0.25 else 0.0
    recoil = max(kick(0.55), kick(0.72))
    bob = (0, rise, 0)
    aim_arms(P, bob=bob, stab=0.0, recoil=recoil, hy=0.19 - 0.04 * crouch, hands_dz=-0.02 * crouch)
    for n in ('Spine', 'Spine1', 'Spine2'):
        P.rot(n, rx=-2 * recoil)


# ------------------------------------------------------------------ KATANA
# claves: t, G (agarre der, marco del pecho), bd (hoja), torso_yaw, torso_pitch, lunge_z, drop
def _k(t, G, bd, ty, tp, lz, dr, rfz, rfy, lfz):
    return (t, [*G, *unit(v3(*bd)), ty, tp, lz, dr, rfz, rfy, lfz])


COMBO_T = 2.8
COMBO = [
    _k(0.00, (-0.06, -0.10, 0.38), (0, 0.2, 1), 0, 5, 0.00, 0.06, 0.20, 0.0, -0.20),
    _k(0.40, (-0.12, 0.38, 0.10), (-0.1, 0.8, -0.55), -22, -4, -0.03, 0.07, 0.20, 0.0, -0.20),
    _k(0.58, (0.08, -0.02, 0.50), (0.55, -0.45, 0.70), 25, 22, 0.10, 0.14, 0.38, 0.05, -0.18),
    _k(0.72, (0.20, -0.28, 0.40), (0.85, -0.45, 0.25), 35, 28, 0.14, 0.16, 0.40, 0.0, -0.12),
    _k(0.95, (0.20, -0.28, 0.40), (0.85, -0.45, 0.25), 33, 26, 0.14, 0.16, 0.40, 0.0, -0.10),
    _k(1.15, (-0.02, 0.10, 0.50), (-0.2, 0.55, 0.8), 10, 10, 0.12, 0.13, 0.40, 0.0, -0.05),
    _k(1.32, (-0.18, 0.30, 0.35), (-0.65, 0.6, 0.45), -15, 0, 0.08, 0.10, 0.40, 0.0, 0.00),
    _k(1.55, (-0.30, 0.05, 0.30), (-0.9, 0.1, 0.3), -35, 5, 0.04, 0.10, 0.40, 0.0, 0.00),
    _k(1.78, (0.00, 0.00, 0.50), (0.0, 0.0, 1.0), 0, 10, 0.10, 0.13, 0.40, 0.0, 0.05),
    _k(1.95, (0.30, 0.02, 0.30), (0.9, 0.05, 0.3), 40, 12, 0.12, 0.14, 0.40, 0.0, 0.08),
    _k(2.40, (-0.06, -0.10, 0.38), (0, 0.2, 1), 0, 5, 0.00, 0.06, 0.20, 0.0, -0.20),
    _k(2.80, (-0.06, -0.10, 0.38), (0, 0.2, 1), 0, 5, 0.00, 0.06, 0.20, 0.0, -0.20),
]
combo_fn = keyfn(COMBO)


def katana_arms(P, t, scale=1.0, stab_bob=(0, 0, 0)):
    c = combo_fn(t % COMBO_T)
    G, bd, ty, tp, lz, dr = c[0:3], c[3:6], c[6], c[7], c[8], c[9]
    ty, tp = ty * scale, tp * scale
    for n in ('Spine', 'Spine1', 'Spine2'):
        P.rot(n, rx=tp / 3, ry=ty / 3)
    P.rot('Head', ry=-ty * 0.4, rx=-tp * 0.4)
    D = P.chest_delta()
    base = P.pos('Spine2')
    Gw = base + D @ G
    Lw = Gw - 0.15 * (D @ unit(bd))
    # puntos de agarre absolutos: la mano der. en la empuñadura
    P.ik('RightArm', 'RightForeArm', 'RightHand', Gw, v3(-1.0, -0.3, -0.4))
    P.ik('LeftArm', 'LeftForeArm', 'LeftHand', Lw, v3(1.0, -0.3, -0.4))
    P.curl('R', 55)
    P.curl('L', 55)
    return c


def katana_stand(P, t):
    c = combo_fn(t % COMBO_T)
    lz, dr, rfz, rfy, lfz = c[8], c[9], c[10], c[11], c[12]
    P.set_hips(0, -dr, lz)
    P.rot('Hips', ry=-c[6] * 0.35, rx=c[7] * 0.2)
    katana_arms(P, t, scale=0.8)
    legs_ik(P, {'R': (-0.15, ANK_Y + rfy, ANK_Z + rfz, 0), 'L': (0.14, ANK_Y, ANK_Z + lfz, 0)}, P.hipsT)


def katana_walk(P, t):
    T = 1.4
    ph = locomotion(P, t, T, L=0.58, duty=0.62, lift=0.08, drop=0.05, bob=0.018, lean=4,
                    yaw_h=3, yaw_c=0, foot_x=0.12)
    katana_arms(P, t, scale=0.55)


def katana_run(P, t):
    T = 0.70
    ph = locomotion(P, t, T, L=0.9, duty=0.36, lift=0.24, drop=0.12, bob=0.035, lean=12,
                    yaw_h=5, yaw_c=0, run=True, foot_x=0.1, front_bias=0.04)
    katana_arms(P, t, scale=0.5)


# ------------------------------------------------------------------ RODAR
def roll(P, t):
    T = 1.25
    u = t / T
    tuck = keyfn([(0, 0), (0.16, 0.35), (0.28, 1.0), (0.62, 1.0), (0.78, 0.5), (0.9, 0.1), (1.0, 0)])(u)
    ang = keyfn([(0, 0), (0.2, 25), (0.30, 70), (0.62, 300), (0.74, 360), (1.0, 360)])(u)
    hy = keyfn([(0, 0.0), (0.16, -0.16), (0.28, -0.50), (0.62, -0.50), (0.78, -0.36), (0.9, -0.15), (1.0, 0.0)])(u) - 0.0
    hz = keyfn([(0, 0), (0.2, 0.05), (0.3, 0.0), (1, 0)])(u)
    P.set_hips(0, hy, hz)
    P.rot('Hips', rx=ang + 6 * tuck)
    for n, k in (('Spine', 38), ('Spine1', 34), ('Spine2', 28)):
        P.rot(n, rx=k * tuck)
    P.rot('Neck', rx=14 * tuck)
    P.rot('Head', rx=12 * tuck)
    # piernas en bola
    for s, nm in (('L', 'Left'), ('R', 'Right')):
        P.rot(nm + 'UpLeg', rx=-(140 * tuck) , rz=-6 * SIDE[s] * tuck)
        P.rot(nm + 'Leg', rx=150 * tuck)
        P.rot(nm + 'Foot', rx=20 * tuck)
    # al inicio/final los pies siguen en el suelo (IK mezcla)
    w_ground = 1.0 - smooth(tuck * 3.0)
    if w_ground > 0.001:
        pass
    # brazos abrazando las piernas
    D = P.chest_delta()
    base = P.pos('Spine2')
    for s, nm in (('L', 'Left'), ('R', 'Right')):
        tgt = base + D @ v3(SIDE[s] * 0.17, -0.12 * tuck - 0.05, 0.28 * tuck + 0.20 * (1 - tuck))
        P.ik(nm + 'Arm', nm + 'ForeArm', nm + 'Hand', tgt, v3(SIDE[s] * 1.0, 0.0, -0.4))
        P.curl(s, 50)


CLIPS = {
    'Caminar': (1.1, walk),
    'Correr': (0.68, run),
    'Caminar_Apuntando': (1.25, walk_aim),
    'Correr_Tactico_Apuntando': (0.74, run_tac_aim),
    'Brincar': (1.6, jump),
    'Brincar_Disparando': (1.6, jump_shoot),
    'Espadazo_Katana': (COMBO_T, katana_stand),
    'Espadazo_Katana_Caminando': (2.8, katana_walk),
    'Espadazo_Katana_Corriendo': (2.8, katana_run),
    'Rodar': (1.25, roll),
    'Apuntar': (3.0, aim),
}
