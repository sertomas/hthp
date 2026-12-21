"""
Economic and exergoeconomic analysis of the cascade HTHP and the gas heater.

* ``pec_compressor``, ``pec_motor``, ``pec_plate_hx`` — purchased-equipment
  cost correlations (Ommen et al. 2015).
* ``component_tci`` — total capital investment of each HTHP component.
* ``run_economics`` — exergoeconomic analysis of an HTHP design (TRR method).
* ``run_economics_gas_heater`` — cost balance of the gas heater reference:
  fuel and CO2 costs, no capital cost (existing burner).
"""

from exerpy import ExergoeconomicAnalysis

from config import I_EFF, N_YEARS, R_N_OM, R_N_EL, R_N_GAS, R_N_CO2


def _crf(i_eff: float = I_EFF, n: int = N_YEARS) -> float:
    """Capital recovery factor."""
    return i_eff * (1.0 + i_eff) ** n / ((1.0 + i_eff) ** n - 1.0)


def _celf(r_n: float, i_eff: float = I_EFF, n: int = N_YEARS) -> float:
    """Constant-escalation levelization factor, end-of-year convention.

    Multiplying a first-year cost by CELF gives the constant-equivalent
    annual cost over ``n`` years at the discount rate ``i_eff`` and the
    nominal escalation rate ``r_n`` (CELF = 1 for r_n = 0).
    """
    k = (1.0 + r_n) / (1.0 + i_eff)
    return (1.0 - k ** n) / ((1.0 + i_eff) * (1.0 - k)) * _crf(i_eff, n)


# The PEC correlations refer to 2013. Escalation to the analysis year: CEPCI
# 2013 -> 2024, then 2024 -> 2026 at the general escalation rate R_N_OM.
ANALYSIS_REF_YEAR = 2026
_CEPCI_2024_OVER_2013 = 1.4102
_CEPCI_TO_REF_YEAR = (1.0 + R_N_OM) ** (ANALYSIS_REF_YEAR - 2024)

# Installation factor, TCI = F_INSTALL * PEC (Ommen et al. 2015, Table 1).
F_INSTALL = 4.16

# PEC cost correlations (power-law scaling), PEC_y = PEC_W * (X_y / X_W) ^ alpha.
# All pec_*() functions return 2013 costs; component_tci() escalates them.

# Refrigerant -> cost-type mapping (Ommen 2015, Tables 3-4). R1270 and R600
# are proxied onto the R290/R600a Type-2 piston row. R717 has LP and HP rows
# selected at runtime by _r717_class_for() from the discharge pressure.
_FLUID_COST_TYPE = {
    "R290":  "R290_R600a",
    "R600a": "R290_R600a",
    "R1270": "R290_R600a",
    "R600":  "R290_R600a",
    "R717":  "R717_LP",   # default; overridden to R717_HP if p_disch > 28 bar
}

# Switch threshold between R717-LP and R717-HP cost rows [bar]. Equal to
# the LP compressor pressure limit in Ommen Table 3.
_R717_LP_HP_THRESHOLD_BAR = 28.0

# The R717-HP cost data are not disclosed in Ommen Table 4: the LP compressor
# correlation is raised by 50 % as a conservative estimate.
_R717_HP_OVER_LP_FACTOR = 1.5


def _r717_class_for(p_high_bar):
    """Return the Ommen cost class for an R717 stage given its discharge
    pressure: 'R717_LP' (≤ 28 bar) or 'R717_HP' (> 28 bar)."""
    if p_high_bar <= _R717_LP_HP_THRESHOLD_BAR:
        return "R717_LP"
    return "R717_HP"


# --- Compressor: sized by the swept volume flow rate V_suc / eta_vol [m^3/h] ---
_COMP_COST = {
    #                PEC_W [€]                                X_W [m³/h]  alpha
    "R290_R600a":   (19_850,                                  279.8,      0.73),
    "R717_LP":      (11_914,                                  178.4,      0.66),
    "R717_HP":      (11_914 * _R717_HP_OVER_LP_FACTOR,        178.4,      0.66),
}

# --- Electrical motor: sized by shaft power [kW] ---
# Zero for the HC group (rolled into the compressor PEC); priced separately
# for R717.
_MOTOR_COST = {
    #                PEC_W [€]   X_W [kW]    alpha
    "R290_R600a":   (0,          0,          0),
    "R717_LP":      (10_710,     250,        0.65),
    "R717_HP":      (10_710,     250,        0.65),
}

# --- Plate heat exchanger: sized by area [m^2] ---
# Area-dominated and only weakly fluid-dependent, so all rows share one shape.
_PHX_COST = {
    #                PEC_W [€]   X_W [m²]    alpha
    "R290_R600a":   (15_526,     42,         0.8),
    "R717_LP":      (15_526,     42,         0.8),
    "R717_HP":      (15_526,     42,         0.8),
}


def _resolve_cost_type(fluid, p_high_bar=None):
    """Look up the Ommen cost class for a fluid, with R717 routed to LP or
    HP based on ``p_high_bar`` (None ⇒ assume LP)."""
    cost_type = _FLUID_COST_TYPE[fluid]
    if fluid == "R717" and p_high_bar is not None:
        cost_type = _r717_class_for(p_high_bar)
    return cost_type


def pec_compressor(V_dot_m3h, fluid, p_high_bar=None, eta_vol=1.0):
    """
    Purchased-equipment cost of a compressor (reference-year EUR).

    Parameters
    ----------
    V_dot_m3h : float
        Suction volumetric flow rate [m^3/h].
    fluid : str
        Refrigerant name (mapped to a cost-type internally).
    p_high_bar : float, optional
        Cycle high-side (discharge) pressure [bar]. Used to route R717 to
        the LP or HP cost row. Ignored for non-R717 fluids.
    eta_vol : float, optional
        Compressor volumetric efficiency [-]. The correlation is keyed on
        the *displaced* (swept) volume rather than the actual suction
        flow, so the sizing parameter passed into the power law is
        ``V_dot / eta_vol``. Default 1.0 treats the suction flow as the
        displaced volume.

    Returns
    -------
    float
        PEC in reference-year EUR (before CI adjustment).
    """
    cost_type = _resolve_cost_type(fluid, p_high_bar)
    PEC_W, X_W, alpha = _COMP_COST[cost_type]
    return PEC_W * (V_dot_m3h / (eta_vol * X_W)) ** alpha


def pec_motor(W_kW, fluid, p_high_bar=None):
    """
    Purchased-equipment cost of an electrical motor (reference-year EUR).

    Returns 0 for fluid types whose motor cost is already included in the
    compressor correlation (Ommen Table 4: R290 / R600a / R1270 / R600).
    For R717 the motor is priced separately for both LP and HP classes;
    ``p_high_bar`` selects the row.

    Parameters
    ----------
    W_kW : float
        Shaft power [kW].
    fluid : str
        Refrigerant name.
    p_high_bar : float, optional
        Cycle high-side (discharge) pressure [bar]. R717-only.

    Returns
    -------
    float
        PEC in reference-year EUR (before CI adjustment).
    """
    cost_type = _resolve_cost_type(fluid, p_high_bar)
    PEC_W, X_W, alpha = _MOTOR_COST[cost_type]
    if PEC_W == 0:
        return 0.0
    return PEC_W * (W_kW / X_W) ** alpha


def pec_plate_hx(A_m2, fluid, p_high_bar=None):
    """
    Purchased-equipment cost of a plate heat exchanger (reference-year EUR).

    Parameters
    ----------
    A_m2 : float
        Heat-transfer area [m^2].
    fluid : str
        Refrigerant name.
    p_high_bar : float, optional
        Cycle high-side pressure [bar]. R717 only; the LP and HP rows are
        identical (Ommen Table 4 gives no separate HP data).

    Returns
    -------
    float
        PEC in reference-year EUR (before CI adjustment).
    """
    cost_type = _resolve_cost_type(fluid, p_high_bar)
    PEC_W, X_W, alpha = _PHX_COST[cost_type]
    return PEC_W * (A_m2 / X_W) ** alpha


def component_tci(sim):
    """Total capital investment of the HTHP components [EUR of the analysis year].

    TCI = F_INSTALL * PEC, with the PEC escalated from the cost year of the
    correlations to the analysis year. The expansion valves are not priced,
    and the pumps are not included (existing site infrastructure).
    """
    sz = sim["sizing"]
    f1 = sim["fluid_cycle1"]
    f2 = sim["fluid_cycle2"]
    # Discharge pressures route R717 between the LP and HP cost rows
    p_high_c1 = max(p["p"] for p in sim["cycle_states"]["cycle1"]["points"])
    p_high_c2 = max(p["p"] for p in sim["cycle_states"]["cycle2"]["points"])
    pec = {
        "COMP1":  pec_compressor(sz["V_dot_comp1"], f1, p_high_c1,
                                 eta_vol=sz["eta_vol_comp1"]),
        "COMP2":  pec_compressor(sz["V_dot_comp2"], f2, p_high_c2,
                                 eta_vol=sz["eta_vol_comp2"]),
        "SRC_HX": pec_plate_hx(sz["A_src_hx"], f1, p_high_c1),
        "IHX":    pec_plate_hx(sz["A_ihx"], f1, p_high_c1),
        "SNK_HX": pec_plate_hx(sz["A_snk_hx"], f2, p_high_c2),
        "MOT1":   pec_motor(sz["W_comp1"], f1, p_high_c1),
        "MOT2":   pec_motor(sz["W_comp2"], f2, p_high_c2),
    }
    return {k: F_INSTALL * cost * _CEPCI_2024_OVER_2013 * _CEPCI_TO_REF_YEAR
            for k, cost in pec.items()}


def run_economics(sim, full_load_hours, e1_c_ct_kwh):
    """
    Run a full exergoeconomic analysis on a pre-computed HTHP simulation.

    Converts the TCI of every component to cost rates (TRR method: capital
    recovery plus levelized O&M costs) and solves the cost balances with
    exerpy's ``ExergoeconomicAnalysis``.

    Parameters
    ----------
    sim : dict
        Output of ``simulate_hthp`` (must not be ``None``).
    full_load_hours : float
        Annual full-load operating hours [h/a].
    e1_c_ct_kwh : float
        Electricity price [ct/kWh].

    Returns
    -------
    dict or None
        ``None`` on failure.  Otherwise a dict with keys:

        - **c_P** — specific product cost [EUR/GJ].
        - **Z_sum** — total hourly cost rate [EUR/h].
        - **exergoeco** — ``ExergoeconomicAnalysis`` object.
    """
    try:
        # Electricity (pure exergy): ct/kWh -> EUR/GJ, levelized
        e1_c_lev = e1_c_ct_kwh / 0.36 * _celf(R_N_EL)

        tci = component_tci(sim)
        tci.update(VAL1=0.0, VAL2=0.0)

        # Cost rates [EUR/h]: capital recovery TCI * CRF / tau plus O&M costs
        # (3 % of the TCI in the first year, levelized) per operating hour
        crf = _crf()
        celf_om = _celf(R_N_OM)
        cost_dict = {f"{name}_Z": t * crf / full_load_hours
                     + 0.03 * t * celf_om / full_load_hours
                     for name, t in tci.items()}
        cost_dict["e1_c"] = e1_c_lev
        cost_dict["11_c"] = 0.0   # source water inlet (waste heat)
        cost_dict["41_c"] = 0.0   # feed water inlet

        exergoeco = ExergoeconomicAnalysis(sim["ean"])
        exergoeco.run(cost_dict)

        E_P_kW = sim["ean"].E_P / 1000
        c_P = exergoeco.system_costs["C_P"] / E_P_kW * 1e6 / 3600
        Z_sum = exergoeco.system_costs["Z"]
        return {"c_P": c_P, "Z_sum": Z_sum, "exergoeco": exergoeco}
    except Exception as e:
        print(f"    Economics failed: {e}")
        return None


def run_economics_gas_heater(sim, full_load_hours, gas_c_ct_kwh,
                              co2_price_eur_per_t=0.0):
    """
    Compute the specific product cost for the gas heater reference.

    Retrofit assumption: the existing burner has no capital and O&M costs, so
    the balance reduces to the fuel costs plus the CO2 costs,
    ``C_P = c_gas * Q_gas + c_CO2 * m_CO2``.

    Parameters
    ----------
    sim : dict
        Output of ``simulate_gas_heater``.
    full_load_hours : float
        Annual full-load operating hours [h/a]. Unused under the retrofit
        assumption (kept in signature for API consistency with the other
        ``run_economics_*`` functions).
    gas_c_ct_kwh : float
        Gas price [ct/kWh].
    co2_price_eur_per_t : float, optional
        CO2 price [EUR/tCO2], applied to the CO2 mass flow from
        ``sim["m_dot_CO2"]``. Default 0.0 (no CO2 costs).

    Returns
    -------
    dict
        Keys: **c_P** [EUR/GJ], **Z_sum** [EUR/h] (0 under the retrofit
        assumption), **exergoeco** (``ExergoeconomicAnalysis`` object).
    """
    gas_c = gas_c_ct_kwh / 0.36  # convert ct/kWh → EUR/GJ_LHV (first-year)
    del full_load_hours  # unused under retrofit assumption; kept for API parity

    Q_gas_GJ_per_h = sim["Q_gas"] * 3600 / 1e9   # GJ_LHV/h
    E_F_GJ_per_h   = sim["E_F"]   * 3600 / 1e9   # GJ_chemical-exergy/h

    # Gas and CO2 prices escalate at different nominal rates and are
    # levelized separately.
    celf_gas = _celf(R_N_GAS)
    celf_co2 = _celf(R_N_CO2)

    # Fuel cost rate: gas at LHV price + CO2 charge, both levelized.
    C_fuel_only = gas_c * Q_gas_GJ_per_h * celf_gas               # EUR/h
    m_dot_CO2 = sim.get("m_dot_CO2", 0.0)                         # kg/s
    m_CO2_t_per_h = m_dot_CO2 * 3600.0 / 1000.0                   # tCO2/h
    C_CO2_hourly = co2_price_eur_per_t * m_CO2_t_per_h * celf_co2 # EUR/h
    C_F_hourly = C_fuel_only + C_CO2_hourly                       # EUR/h

    # Specific cost of the methane stream g2 per GJ of exergy. The CO2 costs
    # are part of the fuel costs, so they propagate through C_F to C_P.
    c_g2_GJ_ex = C_F_hourly / E_F_GJ_per_h              # EUR/GJ_ex

    # Components: CC (combustion chamber) + GAS_HX (heat exchanger).
    # Material inputs that need a price set: g1 (air, ambient → 0),
    # g2 (CH4 fuel → c_g2_GJ_ex), w1 (water, ambient → 0).
    cost_dict = {
        "CC_Z":     0.0,        # retrofit ⇒ no CAPEX
        "GAS_HX_Z": 0.0,        # retrofit ⇒ no CAPEX
        "g1_c":     0.0,        # ambient air, zero exergy cost
        "g2_c":     c_g2_GJ_ex, # CH4 fuel (incl. CO2 surcharge)
        "w1_c":     0.0,        # ambient water, zero exergy cost
    }

    exergoeco = ExergoeconomicAnalysis(sim["ean"])
    exergoeco.run(cost_dict)

    E_P_kW = sim["ean"].E_P / 1000
    c_P = exergoeco.system_costs["C_P"] / E_P_kW * 1e6 / 3600
    Z_sum = exergoeco.system_costs["Z"]
    return {"c_P": c_P, "Z_sum": Z_sum, "exergoeco": exergoeco}