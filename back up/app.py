# app.py
# SOFC (coflow) 面内分布シミュレータ : CELL TEMP / CD / P_O2
# - session_state保持
# - 設定JSONのダウンロード/貼り付け復元
# - A/Bモデル切替（Bは空気冷却を追加）
#
# NOTE:
# これは「実務CFD」ではなく、傾向再現のための軽量・安定化済みの経験モデルです。

import json
import numpy as np
import streamlit as st


# ----------------------------
# Utilities
# ----------------------------
def clamp(x, lo, hi):
    return float(np.clip(x, lo, hi))


def arrhenius_scale_np(Ea_J_per_mol, T_K, Tref_K):
    """Scale factor: exp( -Ea/R*(1/T - 1/Tref) )  (numpy array-safe)"""
    R = 8.314462618  # J/mol-K
    T_K = np.asarray(T_K, dtype=float)
    return np.exp((-Ea_J_per_mol / (R * T_K)) - (-Ea_J_per_mol / (R * Tref_K)))


def json_dumps_pretty(d):
    return json.dumps(d, ensure_ascii=False, indent=2, sort_keys=True)


# ----------------------------
# Default config
# ----------------------------
DEFAULT = dict(
    # --- Model switch ---
    model="A",  # "A" or "B"

    # 1) 幾何・メッシュ
    Lx=0.12,  # m
    Ly=0.08,  # m
    Nx=60,
    Ny=40,
    P_atm=1.0,

    # 2) 入口条件（温度・組成）
    Tin_C=700.0,
    Tamb_C=700.0,     # 外気（セル周囲） [°C]
    yH2_in=0.97,
    yH2O_in=0.03,
    yN2_in=0.0,
    yO2_in=0.21,

    # 3) 利用率
    Uf=0.80,
    Uox=0.20,

    # 4) 電気化学（簡略）
    ASR_ref=0.40,      # ohm*cm2 @ Tref
    Tref_C=700.0,
    Ea_ASR=20000.0,    # J/mol
    i0_ref=0.30,       # A/cm2 @ Tref
    Ea_i0=30000.0,     # J/mol
    alpha=0.50,

    # 5) 運転モード
    mode="I_total一定",   # "I_total一定" or "V一定"
    I_total=60.50,        # A
    V_set=0.75,           # V（V一定時）

    # 6) 熱（共通）
    V_thermoneutral=1.30,   # V（発熱の基準っぽく使う）
    h_gas_cell=120.0,       # “温度上昇に効く係数”
    heat_gain=0.15,         # 発熱→温度への効き
    h_env=30.0,             # W/m2-K（外部放熱）
    k_smooth=0.20,          # 面内平滑（温度）
    relax_T=0.35,           # 温度緩和
    enthalpy_carry=0.55,    # 軸方向エンタルピー輸送（A再現で重要）

    # --- Bモデル：空気冷却（追加） ---
    Tin_air_C=700.0,        # 空気（冷却側）入口温度
    h_air=80.0,             # 空気-セル熱伝達係数 [W/m2-K]（簡易）
    air_cool_gain=0.12,     # 空気冷却の効き（0〜1程度のツマミ）

    # 7) 入口活性ブースト（CD入口ピーク）
    inlet_boost_on=True,
    boost_amp=1.40,
    boost_Lfrac=0.04,

    # 8) 拡散限界 i_lim(x)
    ilim_x_on=True,
    i_lim0=2.50,
    L_diff_over_Lx=1.00,
    i_lim_floor=0.22,

    # 10) 安定化
    V_MIN=0.65,
    q_gen_max=350000.0,
    dT_step_max=20.0,

    # 11) 燃料枯渇を“完全ゼロ”にしない
    yH2_floor=0.05,
)


# ----------------------------
# Session state init
# ----------------------------
def ensure_state():
    if "cfg" not in st.session_state:
        st.session_state.cfg = DEFAULT.copy()
    else:
        for k, v in DEFAULT.items():
            if k not in st.session_state.cfg:
                st.session_state.cfg[k] = v


def cfg_get():
    ensure_state()
    return st.session_state.cfg


def cfg_set_many(d):
    ensure_state()
    for k, v in d.items():
        if k in DEFAULT:
            st.session_state.cfg[k] = v


# ----------------------------
# Core helpers (shared)
# ----------------------------
def build_base_maps(cfg):
    Nx = int(cfg["Nx"])
    Ny = int(cfg["Ny"])
    Lx = float(cfg["Lx"])
    Ly = float(cfg["Ly"])

    x = np.linspace(0.0, Lx, Nx)
    y = np.linspace(0.0, Ly, Ny)
    X, Y = np.meshgrid(x, y)  # shape (Ny, Nx)

    Tin_K = cfg["Tin_C"] + 273.15
    Tamb_K = cfg["Tamb_C"] + 273.15
    Tref_K = cfg["Tref_C"] + 273.15

    # inlet boost profile
    if cfg["inlet_boost_on"]:
        Lb = max(1e-9, cfg["boost_Lfrac"] * Lx)
        boost_x = 1.0 + (cfg["boost_amp"] - 1.0) * np.exp(-x / Lb)
    else:
        boost_x = np.ones_like(x)
    boost_map = np.tile(boost_x.reshape(1, -1), (Ny, 1))

    # i_lim(x)
    if cfg["ilim_x_on"]:
        Ld = max(1e-9, cfg["L_diff_over_Lx"] * Lx)
        ilim_x = cfg["i_lim_floor"] + (cfg["i_lim0"] - cfg["i_lim_floor"]) * np.exp(-x / Ld)
    else:
        ilim_x = np.full_like(x, cfg["i_lim0"], dtype=float)
    ilim_map = np.tile(ilim_x.reshape(1, -1), (Ny, 1))

    # cathode pO2 map (simple)
    P_atm = float(cfg["P_atm"])
    yO2_in = float(cfg["yO2_in"])
    Uox = clamp(cfg["Uox"], 0.0, 0.99)
    yO2_x = yO2_in * (1.0 - Uox * (x / max(1e-12, Lx)))
    yO2_x = np.clip(yO2_x, 1e-6, 1.0)
    pO2_map = P_atm * np.tile(yO2_x.reshape(1, -1), (Ny, 1))

    # fuel base availability (simple)
    yH2_in = float(cfg["yH2_in"])
    Uf = clamp(cfg["Uf"], 0.0, 0.99)
    yH2_floor = float(cfg["yH2_floor"])
    yH2_lin = yH2_in * (1.0 - Uf * (x / max(1e-12, Lx)))
    yH2_lin = np.clip(yH2_lin, yH2_floor, 1.0)
    yH2_base = np.tile(yH2_lin.reshape(1, -1), (Ny, 1))

    return x, y, Tin_K, Tamb_K, Tref_K, boost_map, ilim_map, pO2_map, yH2_base


def compute_j_and_heat(cfg, T, Tref_K, boost_map, ilim_map, pO2_map, yH2_base):
    Ny, Nx = T.shape

    ASR_ref = float(cfg["ASR_ref"])
    i0_ref = float(cfg["i0_ref"])
    Ea_ASR = float(cfg["Ea_ASR"])
    Ea_i0 = float(cfg["Ea_i0"])

    yH2_in = float(cfg["yH2_in"])
    yH2_floor = float(cfg["yH2_floor"])
    P_atm = float(cfg["P_atm"])
    yO2_in = float(cfg["yO2_in"])

    mode = cfg["mode"]
    I_total = float(cfg["I_total"])
    V_set = float(cfg["V_set"])
    V_MIN = float(cfg["V_MIN"])
    V_thermo = float(cfg["V_thermoneutral"])

    # area -> average j
    A_cell_cm2 = (float(cfg["Lx"]) * float(cfg["Ly"])) * 1e4
    j_target_avg = I_total / max(1e-9, A_cell_cm2)

    # temperature-dependent ASR/i0
    ASR = ASR_ref * arrhenius_scale_np(Ea_ASR, T, Tref_K)
    i0 = i0_ref * arrhenius_scale_np(Ea_i0, T, Tref_K)

    fuel_factor = np.clip((yH2_base - yH2_floor) / max(1e-9, (yH2_in - yH2_floor)), 0.0, 1.0)
    oxy_factor = np.clip(pO2_map / max(1e-9, (P_atm * yO2_in)), 0.0, 1.0)
    act_factor = np.clip((i0 / max(1e-9, i0_ref)), 0.2, 5.0) ** (0.15)

    shape = boost_map * (0.25 + 0.75 * fuel_factor) * (0.25 + 0.75 * oxy_factor) * act_factor

    if mode == "V一定":
        V_avail = np.maximum(V_MIN, V_thermo)
        j_v = np.maximum(0.0, (V_avail - V_set)) / np.maximum(1e-6, ASR)
        j_new = np.minimum(j_v * shape, ilim_map)
        V_local = float(np.clip(V_set, V_MIN, 1.20))
    else:
        j_pre = np.minimum(shape * j_target_avg * 2.0, ilim_map)
        mean_j = float(np.mean(j_pre))
        scale = (j_target_avg / mean_j) if mean_j > 1e-12 else 1.0
        j_new = np.minimum(j_pre * scale, ilim_map)
        V_local = 0.80

    # heat generation (very simplified)
    q_gen = j_new * (V_thermo - V_local)   # W/cm2
    q_gen = q_gen * 1e4                    # -> W/m2
    q_gen = np.clip(q_gen, 0.0, float(cfg["q_gen_max"]))

    return j_new, q_gen


# ----------------------------
# Model A
# ----------------------------
def build_fields_A(cfg):
    x, y, Tin_K, Tamb_K, Tref_K, boost_map, ilim_map, pO2_map, yH2_base = build_base_maps(cfg)

    Nx = int(cfg["Nx"])
    Ny = int(cfg["Ny"])

    # init
    T = np.full((Ny, Nx), Tin_K, dtype=float)
    j = np.full((Ny, Nx), 0.0, dtype=float)

    n_iter = 35
    relax_T = clamp(cfg["relax_T"], 0.05, 0.95)
    k_smooth = clamp(cfg["k_smooth"], 0.0, 1.0)
    carry = clamp(cfg["enthalpy_carry"], 0.0, 1.0)

    h_gas_cell = max(1e-6, float(cfg["h_gas_cell"]))
    heat_gain = float(cfg["heat_gain"])
    h_env = float(cfg["h_env"])
    dT_step_max = float(cfg["dT_step_max"])

    for _ in range(n_iter):
        j_new, q_gen = compute_j_and_heat(cfg, T, Tref_K, boost_map, ilim_map, pO2_map, yH2_base)

        # env cooling tendency
        cool_env = (h_env / max(1.0, h_gas_cell)) * (T - Tamb_K)
        cool_env = np.clip(cool_env, -dT_step_max, dT_step_max)

        # update along x (A3)
        T_new = T.copy()
        T_new[:, 0] = Tin_K

        for ix in range(1, Nx):
            dT_heat = (q_gen[:, ix - 1] / h_gas_cell) * heat_gain
            dT_heat = np.clip(dT_heat, -dT_step_max, dT_step_max)

            T_new[:, ix] = T_new[:, ix - 1] + carry * dT_heat - 0.20 * cool_env[:, ix - 1]

        if k_smooth > 0:
            Ts = T_new.copy()
            Ts[1:-1, :] = (1 - k_smooth) * T_new[1:-1, :] + (k_smooth / 2) * (T_new[0:-2, :] + T_new[2:, :])
            T_new = Ts

        T = (1 - relax_T) * T + relax_T * T_new
        j = 0.7 * j + 0.3 * j_new

    return x, y, T, j, pO2_map, None  # last None for T_air


# ----------------------------
# Model B (adds air cooling)
# ----------------------------
def build_fields_B(cfg):
    x, y, Tin_K, Tamb_K, Tref_K, boost_map, ilim_map, pO2_map, yH2_base = build_base_maps(cfg)

    Nx = int(cfg["Nx"])
    Ny = int(cfg["Ny"])

    Tin_air_K = float(cfg.get("Tin_air_C", 700.0)) + 273.15
    h_air = float(cfg.get("h_air", 80.0))
    air_cool_gain = float(cfg.get("air_cool_gain", 0.12))

    # init
    T = np.full((Ny, Nx), Tin_K, dtype=float)
    T_air = np.full((Ny, Nx), Tin_air_K, dtype=float)
    j = np.full((Ny, Nx), 0.0, dtype=float)

    n_iter = 35
    relax_T = clamp(cfg["relax_T"], 0.05, 0.95)
    k_smooth = clamp(cfg["k_smooth"], 0.0, 1.0)
    carry = clamp(cfg["enthalpy_carry"], 0.0, 1.0)

    h_gas_cell = max(1e-6, float(cfg["h_gas_cell"]))
    heat_gain = float(cfg["heat_gain"])
    h_env = float(cfg["h_env"])
    dT_step_max = float(cfg["dT_step_max"])

    # air warming factor (simple coflow air temperature rise)
    # bigger when h_air or air_cool_gain is bigger
    air_warm = clamp(0.25 * (h_air / max(1.0, h_gas_cell)) * air_cool_gain, 0.0, 0.8)

    for _ in range(n_iter):
        j_new, q_gen = compute_j_and_heat(cfg, T, Tref_K, boost_map, ilim_map, pO2_map, yH2_base)

        cool_env = (h_env / max(1.0, h_gas_cell)) * (T - Tamb_K)
        cool_env = np.clip(cool_env, -dT_step_max, dT_step_max)

        T_new = T.copy()
        Tair_new = T_air.copy()

        T_new[:, 0] = Tin_K
        Tair_new[:, 0] = Tin_air_K

        for ix in range(1, Nx):
            # heat carried downstream
            dT_heat = (q_gen[:, ix - 1] / h_gas_cell) * heat_gain
            dT_heat = np.clip(dT_heat, -dT_step_max, dT_step_max)

            # air cooling: proportional to (T_cell - T_air)
            q_air = h_air * (T_new[:, ix - 1] - Tair_new[:, ix - 1])  # W/m2
            dT_air = (q_air / h_gas_cell) * air_cool_gain
            dT_air = np.clip(dT_air, -dT_step_max, dT_step_max)

            # update air temperature (coflow warming)
            Tair_new[:, ix] = Tair_new[:, ix - 1] + air_warm * (T_new[:, ix - 1] - Tair_new[:, ix - 1])

            # update cell temperature
            T_new[:, ix] = (
                T_new[:, ix - 1]
                + carry * dT_heat
                - 0.20 * cool_env[:, ix - 1]
                - dT_air
            )

        if k_smooth > 0:
            Ts = T_new.copy()
            Ts[1:-1, :] = (1 - k_smooth) * T_new[1:-1, :] + (k_smooth / 2) * (T_new[0:-2, :] + T_new[2:, :])
            T_new = Ts

        T = (1 - relax_T) * T + relax_T * T_new
        T_air = (1 - relax_T) * T_air + relax_T * Tair_new
        j = 0.7 * j + 0.3 * j_new

    return x, y, T, j, pO2_map, T_air


# ----------------------------
# Metrics
# ----------------------------
def summarize(cfg, T, j, pO2, T_air=None):
    T_C = T - 273.15
    Tmax = float(np.max(T_C))
    Tavg = float(np.mean(T_C))
    Tstd = float(np.std(T_C))

    CD_avg = float(np.mean(j))
    CD_max = float(np.max(j))

    pO2_avg = float(np.mean(pO2))
    pO2_min = float(np.min(pO2))

    mode = cfg["mode"]
    I_total = float(cfg["I_total"])

    if mode == "V一定":
        V_avg = float(cfg["V_set"])
    else:
        V_avg = float(np.clip(0.82 - 0.05 * (CD_avg - 0.6), cfg["V_MIN"], 0.95))

    eta_el = float(np.clip(V_avg / 1.25, 0.0, 0.85))

    out = dict(
        Tmax=Tmax, Tavg=Tavg, Tstd=Tstd,
        CD_avg=CD_avg, CD_max=CD_max,
        pO2_avg=pO2_avg, pO2_min=pO2_min,
        I_total=I_total, V_avg=V_avg, eta_el=eta_el
    )

    if T_air is not None:
        Tair_C = T_air - 273.15
        out["Tair_out_avg"] = float(np.mean(Tair_C[:, -1]))
        out["Tair_out_max"] = float(np.max(Tair_C[:, -1]))

    return out


# ----------------------------
# Plotly surface
# ----------------------------
def plot_surface(x, y, Z, title, zlabel):
    import plotly.graph_objects as go
    Xg, Yg = np.meshgrid(x, y)
    fig = go.Figure(
        data=[go.Surface(
            x=Xg, y=Yg, z=Z,
            contours={"z": {"show": True, "usecolormap": True, "highlightcolor": "black", "project_z": True}}
        )]
    )
    fig.update_layout(
        title=title,
        margin=dict(l=0, r=0, t=40, b=0),
        scene=dict(
            xaxis_title="x (flow direction, m)",
            yaxis_title="y (width, m)",
            zaxis_title=zlabel
        ),
        height=420
    )
    return fig


# ----------------------------
# UI
# ----------------------------
st.set_page_config(page_title="SOFC (coflow) 面内分布シミュレータ", layout="wide")
ensure_state()
cfg = cfg_get()

st.title("SOFC（coflow）面内分布シミュレータ：CELL TEMP / CD / P_O2")

left, main = st.columns([0.28, 0.72], gap="large")

with left:
    st.subheader("0) 設定の保存・復元（JSON）")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("初期値に戻す", use_container_width=True):
            st.session_state.cfg = DEFAULT.copy()
            st.rerun()

    cfg_json = json_dumps_pretty(cfg)
    with c2:
        st.download_button(
            "設定JSONをダウンロード",
            data=cfg_json.encode("utf-8"),
            file_name="sofc_coflow_settings.json",
            mime="application/json",
            use_container_width=True
        )

    st.caption("下のJSONをコピーして保存できます。貼り付けて復元も可能です。")
    st.text_area("現在の設定（JSON）", cfg_json, height=180)

    st.divider()
    st.caption("保存したJSONを貼り付け → 復元")
    restore_text = st.text_area("復元用JSON（貼り付け）", "", height=140, key="restore_json_text")
    rc1, rc2 = st.columns(2)
    with rc1:
        if st.button("JSONから復元", use_container_width=True):
            txt = (restore_text or "").strip()
            if txt == "":
                st.error("JSONが空です。貼り付けてから復元してください。")
            else:
                try:
                    d = json.loads(txt)
                    if not isinstance(d, dict):
                        st.error("JSONは辞書形式（{...}）である必要があります。")
                    else:
                        cfg_set_many(d)
                        st.success("復元しました。")
                        st.rerun()
                except Exception as e:
                    st.error(f"JSON解析に失敗: {e}")
    with rc2:
        if st.button("復元欄をクリア", use_container_width=True):
            st.session_state.restore_json_text = ""
            st.rerun()

    st.divider()

    # --- model selector ---
    st.subheader("モデル選択")
    cfg["model"] = st.radio(
        "計算モデル",
        ["A", "B"],
        index=0 if cfg.get("model", "A") == "A" else 1
    )
    st.caption("※ Bモデルは空気冷却（Tin_air_C / h_air / air_cool_gain）を追加します。")

    st.subheader("1) 幾何・メッシュ")
    cfg["Lx"] = st.number_input("Lx [m]", 0.01, 1.0, value=float(cfg["Lx"]), step=0.01)
    cfg["Ly"] = st.number_input("Ly [m]", 0.01, 1.0, value=float(cfg["Ly"]), step=0.01)
    cfg["Nx"] = st.number_input("Nx", 10, 300, value=int(cfg["Nx"]), step=5)
    cfg["Ny"] = st.number_input("Ny", 10, 300, value=int(cfg["Ny"]), step=5)
    cfg["P_atm"] = st.number_input("P_atm [atm]", 0.5, 5.0, value=float(cfg["P_atm"]), step=0.1)

    st.subheader("2) 入口条件")
    cfg["Tin_C"] = st.number_input("Tin [°C]", 400.0, 1000.0, value=float(cfg["Tin_C"]), step=10.0)
    cfg["yH2_in"] = st.slider("y(H2) inlet", 0.0, 1.0, value=float(cfg["yH2_in"]), step=0.01)
    cfg["yH2O_in"] = st.slider("y(H2O) inlet", 0.0, 1.0, value=float(cfg["yH2O_in"]), step=0.01)
    cfg["yN2_in"] = st.slider("y(N2) inlet (自動補正はしない)", 0.0, 1.0, value=float(cfg["yN2_in"]), step=0.01)

    st.markdown("**Uf / Uox（参考）**")
    cuf, cux = st.columns(2)
    with cuf:
        cfg["Uf"] = st.slider("Uf（燃料利用率）", 0.10, 0.95, value=float(cfg["Uf"]), step=0.01)
    with cux:
        cfg["Uox"] = st.slider("Uox（空気利用率）", 0.05, 0.60, value=float(cfg["Uox"]), step=0.01)

    st.subheader("3) 電気化学（簡略）")
    cfg["ASR_ref"] = st.number_input("ASR_ref [ohm*cm2] @Tref", 0.05, 2.0, value=float(cfg["ASR_ref"]), step=0.05)
    cfg["Tref_C"] = st.number_input("Tref [°C]", 500.0, 900.0, value=float(cfg["Tref_C"]), step=10.0)
    cfg["Ea_ASR"] = st.number_input("Ea_ASR [J/mol]", 0.0, 80000.0, value=float(cfg["Ea_ASR"]), step=1000.0)
    cfg["i0_ref"] = st.number_input("i0_ref [A/cm2] @Tref", 0.01, 5.0, value=float(cfg["i0_ref"]), step=0.05)
    cfg["Ea_i0"] = st.number_input("Ea_i0 [J/mol]", 0.0, 80000.0, value=float(cfg["Ea_i0"]), step=1000.0)
    cfg["alpha"] = st.slider("alpha", 0.1, 0.9, value=float(cfg["alpha"]), step=0.05)

    st.subheader("4) 運転モード")
    cfg["mode"] = st.selectbox("モード", ["I_total一定", "V一定"], index=0 if cfg["mode"] == "I_total一定" else 1)
    if cfg["mode"] == "I_total一定":
        cfg["I_total"] = st.number_input("全電流 I_total [A]", 1.0, 500.0, value=float(cfg["I_total"]), step=1.0)
    else:
        cfg["V_set"] = st.number_input("セル電圧 V_set [V]", 0.50, 0.95, value=float(cfg["V_set"]), step=0.01)

    st.subheader("5) 熱（共通）")
    cfg["V_thermoneutral"] = st.number_input("V_thermoneutral [V]", 0.8, 2.0, value=float(cfg["V_thermoneutral"]), step=0.02)
    cfg["h_gas_cell"] = st.number_input("h_gas_cell（等価係数）", 20.0, 500.0, value=float(cfg["h_gas_cell"]), step=10.0)
    cfg["heat_gain"] = st.number_input("heat_gain（発熱→温度）", 0.00, 1.00, value=float(cfg["heat_gain"]), step=0.01)
    cfg["enthalpy_carry"] = st.slider("enthalpy_carry（軸方向輸送）", 0.0, 1.0, value=float(cfg["enthalpy_carry"]), step=0.05)
    cfg["k_smooth"] = st.slider("k_smooth（面内平滑）", 0.0, 0.8, value=float(cfg["k_smooth"]), step=0.05)
    cfg["relax_T"] = st.slider("relax_T（緩和）", 0.05, 0.95, value=float(cfg["relax_T"]), step=0.05)

    st.subheader("6) 入口活性ブースト")
    cfg["inlet_boost_on"] = st.checkbox("入口活性ブーストON", value=bool(cfg["inlet_boost_on"]))
    cfg["boost_amp"] = st.number_input("boost_amp", 1.00, 3.00, value=float(cfg["boost_amp"]), step=0.05)
    cfg["boost_Lfrac"] = st.number_input("boost_Lfrac（減衰長さ/Lx）", 0.005, 0.30, value=float(cfg["boost_Lfrac"]), step=0.005)

    st.subheader("7) 外部放熱 / 空気冷却（Bモデル）")
    cfg["Tamb_C"] = st.number_input("外気温 Tamb [°C]", 400.0, 900.0, value=float(cfg["Tamb_C"]), step=10.0)
    cfg["h_env"] = st.number_input("外部放熱 h_env [W/m2-K]", 0.0, 500.0, value=float(cfg["h_env"]), step=5.0)

    cfg["Tin_air_C"] = st.number_input("Tin_air_C（空気入口温度）[°C]", 200.0, 1000.0, value=float(cfg["Tin_air_C"]), step=10.0)
    cfg["h_air"] = st.number_input("h_air（空気-セル）[W/m2-K]", 0.0, 500.0, value=float(cfg["h_air"]), step=5.0)
    cfg["air_cool_gain"] = st.number_input("air_cool_gain（空気冷却の効き）", 0.0, 1.0, value=float(cfg["air_cool_gain"]), step=0.01)

    st.subheader("8) 拡散限界 i_lim(x)")
    cfg["ilim_x_on"] = st.checkbox("i_lim を x依存にする（ON推奨）", value=bool(cfg["ilim_x_on"]))
    cfg["i_lim0"] = st.number_input("i_lim0 [A/cm2]", 0.2, 10.0, value=float(cfg["i_lim0"]), step=0.1)
    cfg["L_diff_over_Lx"] = st.number_input("L_diff/Lx", 0.05, 5.0, value=float(cfg["L_diff_over_Lx"]), step=0.05)
    cfg["i_lim_floor"] = st.number_input("i_lim_floor [A/cm2]", 0.0, 5.0, value=float(cfg["i_lim_floor"]), step=0.01)

    st.subheader("9) 安定化")
    cfg["V_MIN"] = st.number_input("V_MIN [V]", 0.40, 0.80, value=float(cfg["V_MIN"]), step=0.01)
    cfg["q_gen_max"] = st.number_input("q_gen_max [W/m2]", 10000.0, 800000.0, value=float(cfg["q_gen_max"]), step=10000.0)
    cfg["dT_step_max"] = st.number_input("ΔT_step_max [K/step]", 1.0, 80.0, value=float(cfg["dT_step_max"]), step=1.0)

    st.subheader("10) yH2 floor")
    cfg["yH2_floor"] = st.slider("yH2_floor", 0.00, 0.20, value=float(cfg["yH2_floor"]), step=0.01)

    st.divider()
    run = st.button("計算する", type="primary", use_container_width=True)


with main:
    if run:
        st.session_state.cfg = cfg.copy()

        if cfg.get("model", "A") == "B":
            x, y, T, j, pO2, T_air = build_fields_B(cfg)
        else:
            x, y, T, j, pO2, T_air = build_fields_A(cfg)

        s = summarize(cfg, T, j, pO2, T_air=T_air)

        # top metrics
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("CELL TEMP max [°C]", f"{s['Tmax']:.1f}")
        m2.metric("CELL TEMP avg [°C]", f"{s['Tavg']:.1f}")
        m3.metric("CELL TEMP DEV (std) [°C]", f"{s['Tstd']:.1f}")
        m4.metric("CD avg [A/cm²]", f"{s['CD_avg']:.3f}")
        m5.metric("CD max [A/cm²]", f"{s['CD_max']:.3f}")
        m6.metric("Cathode pO2 avg/min [atm]", f"{s['pO2_avg']:.3f} / {s['pO2_min']:.3f}")

        m7, m8, m9 = st.columns(3)
        m7.metric("I_total [A]", f"{s['I_total']:.2f}")
        m8.metric("V_avg [V]", f"{s['V_avg']:.3f}")
        m9.metric("η_el (proxy)", f"{s['eta_el']:.3f}")

        if cfg.get("model", "A") == "B" and ("Tair_out_avg" in s):
            st.caption(f"（B）空気出口温度の目安：avg {s['Tair_out_avg']:.1f} °C / max {s['Tair_out_max']:.1f} °C")

        # plots
        Tc = T - 273.15
        figT = plot_surface(x, y, Tc, "CELL TEMP [°C] (surface + contours)", "T [°C]")
        figJ = plot_surface(x, y, j, "CD [A/cm²] (surface + contours)", "j [A/cm²]")
        figP = plot_surface(x, y, pO2, "Cathode pO2 [atm] (surface + contours)", "pO2 [atm]")

        cA, cB = st.columns(2)
        with cA:
            st.plotly_chart(figT, use_container_width=True)
        with cB:
            st.plotly_chart(figJ, use_container_width=True)
        st.plotly_chart(figP, use_container_width=True)

    else:
        st.info("左の条件を設定して「計算する」を押してください。")
        st.caption("Aのコツ：enthalpy_carry 0.55〜0.85、heat_gain 0.10〜0.20 で調整。Bは空気冷却も効きます。")
