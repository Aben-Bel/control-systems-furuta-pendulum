# ═══════════════════════════════════════════════════════════════
# CELL 1 — paste this into one Marimo cell (runs once)
# ═══════════════════════════════════════════════════════════════

get_fsim, set_fsim = mo.state({
    "x":      [0.0, 0.02, 0.0, 0.0],   # [theta1, phi, theta1_dot, phi_dot]
    "hist":   [],                        # phi angle history
    "step":   0,                         # total steps taken
    "playing": False,                    # auto-play mode
    "cl":      False,                    # closed-loop control on/off
    "phi0":    0.02,                     # initial angle (rad)
    "pv_pp":   0,                        # previous play button value
    "pv_st":   0,                        # previous step button value
    "pv_rs":   0,                        # previous reset button value
})


# ═══════════════════════════════════════════════════════════════
# CELL 2 — paste this into a second Marimo cell
# ═══════════════════════════════════════════════════════════════

import math as _math
import matplotlib.pyplot as _plt
import matplotlib.patches as _mpa
import numpy as _np

# ── Furuta physics (Cazzolato & Prime 2011, eq.31) ──────────────
_G=9.81;_RM=8.4;_KM=0.042
_L1=0.085;_l1=0.0425;_m1=0.095;_J1=5.72e-5;_b1=1e-3
_L2=0.129;_l2=0.0645;_m2=0.024;_J2=3.33e-5;_b2=5e-5
_J1p=_J1+_m1*_l1**2
_J2p=_J2+_m2*_l2**2
_J0p=_J1p+_m2*_L1**2
_DEN=_J0p*_J2p-(_m2*_L1*_l2)**2
_H=0.001

# Controller gains: pendulum poles at -8 ± 8j
_B41e=(_m2*_L1*_l2/_DEN)*_KM/_RM
_A42=_G*_m2*_l2*_J0p/_DEN
_CK1=(_A42+128)/_B41e
_CK2=16/_B41e

def _ff(s, V):
    th1,phi,d1,d2 = s
    t1 = _KM*(V-_KM*d1)/_RM
    sp=_math.sin(phi); cp=_math.cos(phi); s2=_math.sin(2*phi)
    ml=_m2*_L1*_l2
    M11=_J0p+_J2p*sp**2; M12=-ml*cp; M22=_J2p
    dM=M11*M22-M12**2
    R1=t1-ml*sp*d2**2-d1*d2*_J2p*s2-_b1*d1
    R2=0.5*d1**2*_J2p*s2-_b2*d2+_G*_m2*_l2*sp
    if abs(dM)<1e-15: return [d1,d2,0,0]
    return [d1,d2,(M22*R1-M12*R2)/dM,(M11*R2-M12*R1)/dM]

def _rk4(s, V):
    h=_H
    k1=_ff(s,V)
    k2=_ff([s[i]+h/2*k1[i] for i in range(4)],V)
    k3=_ff([s[i]+h/2*k2[i] for i in range(4)],V)
    k4=_ff([s[i]+h*k3[i]   for i in range(4)],V)
    return [s[i]+h/6*(k1[i]+2*k2[i]+2*k3[i]+k4[i]) for i in range(4)]

def _voltage(x, cl):
    if not cl: return 0.0
    return max(-10., min(10., -(_CK1*x[1]+_CK2*x[3])))

def _do_step(x, step, hist, cl):
    V = _voltage(x, cl)
    x = _rk4(x, V)
    step += 1
    hist = hist + [x[1]]
    if len(hist) > 400: hist = hist[-400:]
    return x, step, hist

# ── Read current state ──────────────────────────────────────────
_s    = get_fsim()
_x    = list(_s["x"])
_hist = list(_s["hist"])
_step = _s["step"]
_pl   = _s["playing"]
_cl   = _s["cl"]
_phi0 = _s["phi0"]

# ── UI elements ─────────────────────────────────────────────────
_btn_pp  = mo.ui.button(label="⏸ Pause" if _pl else "▶ Play")
_btn_st  = mo.ui.button(label="→ Step")
_btn_rs  = mo.ui.button(label="↺ Reset")
_sw_cl   = mo.ui.switch(label="Closed loop", value=_cl)
_sl_spd  = mo.ui.slider(1, 25, value=8,  label="Speed ×",  show_value=True)
_sl_phi0 = mo.ui.slider(1, 30, value=int(_phi0*100), label="φ₀ (deg)", show_value=True)

# Refresh drives animation — only active when playing
_ref = mo.ui.refresh(default_interval="50ms")

# ── Handle interactions ─────────────────────────────────────────
_ns = dict(_s)

if _btn_pp.value > _s["pv_pp"]:
    _pl = not _pl
    _ns.update({"playing": _pl, "pv_pp": _btn_pp.value})

if _btn_st.value > _s["pv_st"] and not _pl:
    _x, _step, _hist = _do_step(_x, _step, _hist, _cl)
    _ns.update({"x": _x, "hist": _hist, "step": _step, "pv_st": _btn_st.value})

if _btn_rs.value > _s["pv_rs"]:
    _phi0 = _sl_phi0.value / 100.0
    _x = [0., _phi0, 0., 0.]
    _hist = []; _step = 0; _pl = False
    _ns.update({"x": _x, "hist": _hist, "step": _step,
                "playing": False, "phi0": _phi0, "pv_rs": _btn_rs.value})

if _sw_cl.value != _cl:
    _cl = _sw_cl.value
    _ns["cl"] = _cl

# Advance simulation when playing (triggered by refresh)
if _pl and _ref.value > 0:
    for _ in range(_sl_spd.value):
        _x, _step, _hist = _do_step(_x, _step, _hist, _cl)
    _ns.update({"x": _x, "hist": _hist, "step": _step})

# Commit state changes
if _ns != dict(_s):
    set_fsim(_ns)

# ── Draw figure ─────────────────────────────────────────────────
_th1, _phi, _th1d, _phid = _x
_V = _voltage(_x, _cl)

_fig, _axs = _plt.subplots(1, 3, figsize=(11, 3.6))
_fig.patch.set_facecolor('#0a0a12')
_fig.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=0.15, wspace=0.25)

for _ax in _axs:
    _ax.set_facecolor('#0d0e1a')
    _ax.tick_params(colors='#3a4a6a', labelsize=7)
    for _sp in _ax.spines.values():
        _sp.set_edgecolor('#1a1b2e')

# ── Panel 1: Top-down arm (horizontal plane) ───────────────────
_a1 = _axs[0]
_a1.set_xlim(-0.12, 0.12); _a1.set_ylim(-0.12, 0.12)
_a1.set_aspect('equal')
_a1.set_title('Top view — arm  (enc 0)', color='#5a6a8a', fontsize=8, pad=4)
_a1.axhline(0, color='#131428', lw=0.8)
_a1.axvline(0, color='#131428', lw=0.8)
_a1.plot([0, _L1*_math.cos(_th1)], [0, _L1*_math.sin(_th1)],
         color='#3d7eff', lw=5, solid_capstyle='round', zorder=3)
_a1.plot(0, 0, 'o', color='#8ab0ff', ms=9, zorder=4)
_a1.plot(_L1*_math.cos(_th1), _L1*_math.sin(_th1),
         'o', color='#3d7eff', ms=5, zorder=5)
# sweep arc
_arc_t = _np.linspace(0, _th1, 60)
_a1.plot(_L1*0.45*_np.cos(_arc_t), _L1*0.45*_np.sin(_arc_t),
         color='#1a2a5a', lw=1.5)
_a1.set_xlabel(f'θ₁ = {_math.degrees(_th1):.1f}°', color='#5a6a8a', fontsize=7)

# ── Panel 2: Side view — pendulum (vertical plane) ─────────────
_a2 = _axs[1]
_a2.set_xlim(-0.18, 0.18); _a2.set_ylim(-0.18, 0.18)
_a2.set_aspect('equal')
_a2.set_title('Side view — pendulum  (enc 1)', color='#5a6a8a', fontsize=8, pad=4)
_a2.axhline(0, color='#131428', lw=0.8)
_a2.plot([0, 0], [-0.175, 0.175], color='#1a2a4a', lw=1, ls='--')

_px = _L2*_math.sin(_phi)
_py = _L2*_math.cos(_phi)                # phi=0 → straight up

_bc = '#00e676' if abs(_phi)<0.15 else '#ffab40' if abs(_phi)<1.2 else '#ff3355'
_a2.plot([0, _px], [0, _py], color='#ff3355', lw=5, solid_capstyle='round', zorder=3)
_a2.plot(0, 0, 'o', color='#8ab0ff', ms=8, zorder=4)
_bob = _mpa.Circle((_px, _py), 0.011, color=_bc, zorder=5)
_a2.add_patch(_bob)
_a2.plot(_px, _py, 'o', color='#0a0a12', ms=3, zorder=6)

_status = 'UPRIGHT' if abs(_phi)<0.15 else 'FALLING' if abs(_phi)<1.2 else 'FALLEN'
_a2.text(0, 0.165, _status, ha='center', va='top', color=_bc, fontsize=7, fontweight='bold')
_a2.set_xlabel(
    f'φ = {_math.degrees(_phi):.1f}°   φ̇ = {_phid:.2f} rad/s   u = {_V:.2f} V',
    color='#5a6a8a', fontsize=7)

# ── Panel 3: Phi angle history (oscilloscope style) ─────────────
_a3 = _axs[2]
_a3.set_title(
    f'φ history   step {_step}   t = {_step*_H:.3f} s',
    color='#5a6a8a', fontsize=8, pad=4)
_a3.set_ylim(-_math.pi-0.3, _math.pi+0.3)
_a3.set_yticks([-_math.pi, -_math.pi/2, 0, _math.pi/2, _math.pi])
_a3.set_yticklabels(['-π', '-π/2', '0', 'π/2', 'π'], color='#3a4a6a', fontsize=7)
_a3.axhline(0,          color='#1a2a4a', lw=1,   ls='--')
_a3.axhline(_math.pi,   color='#1a1a2a', lw=0.5, ls=':')
_a3.axhline(-_math.pi,  color='#1a1a2a', lw=0.5, ls=':')

_lc = '#00e676' if _cl else '#ff3355'
if len(_hist) > 1:
    _a3.plot(_hist, color=_lc, lw=1.2)
    _a3.plot(len(_hist)-1, _hist[-1], 'o', color=_lc, ms=4)

_a3.text(0.98, 0.96,
         'CLOSED LOOP' if _cl else 'OPEN LOOP',
         transform=_a3.transAxes, ha='right', va='top',
         color=_lc, fontsize=7, fontweight='bold')
_a3.set_xlabel('samples', color='#3a4a6a', fontsize=7)

_plt.close(_fig)   # prevent duplicate display

# ── Assemble Marimo output ──────────────────────────────────────
mo.vstack([
    mo.hstack([_btn_pp, _btn_st, _btn_rs,
               mo.Html("&nbsp;&nbsp;"),
               _sw_cl,
               mo.Html("&nbsp;&nbsp;"),
               _sl_spd,
               _sl_phi0]),
    mo.as_html(_fig),
    _ref if _pl else mo.Html(""),   # refresh only renders when playing
])
