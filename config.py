"""
Central configuration for the HTHP comparison study.

Collects all tuneable parameters (fluid lists, economic assumptions,
sensitivity ranges and output paths) in one place so that downstream
modules never hard-code magic numbers.
"""

import os

import numpy as np
from CoolProp.CoolProp import PropsSI

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# ── Fluid combinations ──────────────────────────────────────────────────────
# Lower-cycle / upper-cycle working fluids screened in this study.
FLUIDS_C1 = ["R290", "R1270", "R717"]
FLUIDS_C2 = ["R600a", "R600"]

# ── Base-case economic parameters (first year 2026, nominal EUR) ─────────────
BASE_FULL_LOAD_HOURS = 7500       # h/a

# Electricity price, industry with 20-70 GWh/a, first half of 2026, excl. VAT
# and recoverable taxes (BDEW-Strompreisanalyse, October 2026).
BASE_E1_C = 146.0                 # EUR/MWh

# ── Gas heater reference parameters ──────────────────────────────────────────
# Natural-gas price, industry with 28-278 GWh/a, first half of 2026, excl. VAT
# and recoverable taxes (BDEW-Gaspreisanalyse, October 2026), per MWh of
# higher heating value (Hs): procurement and network charges plus the energy
# tax for manufacturing companies (EnergieStG §2(3) no. 4 minus the relief of
# §54(2) no. 2). The CO2 price is accounted for separately (BASE_CO2_PRICE).
GAS_PRICE_HS_EXCL_TAX = 44.1      # EUR/MWh(Hs)
GAS_ENERGY_TAX_HS = 5.50 - 1.38   # EUR/MWh(Hs)
GAS_PRICE_HS = round(GAS_PRICE_HS_EXCL_TAX + GAS_ENERGY_TAX_HS, 1)   # EUR/MWh(Hs)
# The gas heater model uses prices per MWh of lower heating value (Hi).
HS_TO_HI = 1.11                   # -, Hs/Hi of methane (55.5 / 50.0 MJ/kg)
BASE_GAS_C = round(GAS_PRICE_HS * HS_TO_HI, 1)   # EUR/MWh(Hi)

# ── CO2 price (gas heater reference only) ────────────────────────────────────
# National emissions trading system (BEHG), 2026: upper end of the price
# corridor of 55-65 EUR/t (BEHG §10(2)), at which all 2026 auctions cleared
# (DEHSt). Set to 0 to exclude the CO2 costs.
BASE_CO2_PRICE = 65.0            # EUR/tCO2

# ── Economic levelization parameters ─────────────────────────────────────────
# Discount rate and plant lifetime for the TRR / CELF computation.
I_EFF       = 0.10              # 1/a  effective discount rate
N_YEARS     = 20                # years, plant lifetime

# ── Annual nominal escalation rates (CELF levelization) ──────────────────────
# Electricity and gas: average annual change 2010-2025 of the BDEW price series
# above. CO2: constant rate with the same ratio of levelized to first-year price
# as the nEHS / EU ETS 2 price path 2026-2045 of the UBA projections
# (Kemmler et al. 2026, Table 8).
R_N_OM      = 0.02              # 1/a   O&M and general cost escalation
R_N_EL      = 0.037             # 1/a   electricity
R_N_GAS     = 0.030             # 1/a   natural gas
R_N_CO2     = 0.118             # 1/a   CO2 price

# ── Sensitivity ranges ───────────────────────────────────────────────────────
E1_C_RANGE = np.arange(100, 201, 10.0)  # EUR/MWh, electricity-price sweep

# ── Steam temperature (sink boundary) ───────────────────────────────────────
# Fallback sink steam temperature when no override is passed.
T_STEAM_DEFAULT = 100.0  # °C

# ── Case study: native scale ─────────────────────────────────────────────────
# Sink steam mass flow. Sets Q_H (= m_steam x Dh_vap of water at T_steam),
# about 1.1 MWth across the three steam temperatures.
M_STEAM = 0.5                  # kg/s  sink-side steam mass flow (native scale)

T_STEAM_CASE_DEFAULT = 110.0      # °C  default for the single-design fast path

# Run main.py over each of these temperatures when --t-steam=all (default).
# Output lands under results/case_steam_<int(T)>/ for each one.
T_STEAMS_TO_RUN = [100.0, 110.0, 120.0]
# Folder where the cross-T_steam comparison plots are written.
T_STEAM_COMPARE_DIR_NAME = "case_steam_compare"


def m_steam_label():
    """Display string for the native scale, e.g. ``'m_steam = 0.5 kg/s'``."""
    return f"m_steam = {M_STEAM:g} kg/s"


def p_water_for_T_steam(T_steam_degC):
    """Saturation pressure of water at the given steam temperature [bar]."""
    return PropsSI("P", "T", T_steam_degC + 273.15, "Q", 0, "water") / 1e5


def case_results_dir(T_steam):
    """Return the per-T_steam case-study output directory."""
    return os.path.join(RESULTS_DIR, f"case_steam_{int(T_steam)}")


def case_data_dir(T_steam):
    """``case_steam_<T>/data/`` — economics-pipeline CSV inputs."""
    return os.path.join(case_results_dir(T_steam), "data")


def case_plots_dir(T_steam):
    """``case_steam_<T>/plots/`` — figures of one steam temperature."""
    return os.path.join(case_results_dir(T_steam), "plots")


def case_gas_heater_dir(T_steam):
    """``case_steam_<T>/gas_heater/`` — gas-reference exergoeconomic dump."""
    return os.path.join(case_results_dir(T_steam), "gas_heater")


def t_steam_compare_dir():
    """Return the cross-T_steam comparison output directory."""
    return os.path.join(RESULTS_DIR, T_STEAM_COMPARE_DIR_NAME)

# ── Lift share sensitivity ─────────────────────────────────────────────────
# Fraction of the total lift (T_steam - T_src,in) handled by the lower cycle:
# T34 = T_src,in + lift_share * (T_steam - T_src,in).
LIFT_SHARE_RANGE = [0.30, 0.40, 0.50, 0.60, 0.70]

# ── T_source_in sensitivity ────────────────────────────────────────────────
T_SOURCE_IN_RANGE = list(range(20, 61, 10))  # °C (source water inlet temperature)

# ── Source water constraints ──────────────────────────────────────────────
#    Two modes for defining source water boundary conditions:
#    - "fixed_delta_T": fix T_in and T_out = T_in - SOURCE_DELTA_T (m free)
#    - "fixed_mass_flow": fix T_in and m = SOURCE_MASS_FLOW (T_out free)
SOURCE_DELTA_T = 10                          # K (used only in fixed_delta_T mode)
SOURCE_MASS_FLOW = 15.0                      # kg/s (default for fixed_mass_flow mode;
                                              # T_in fixed, T_src,out free)


# ── Helpers ──────────────────────────────────────────────────────────────────

def lift_share_to_T34(lift_share, T_source_in, T_steam=None):
    """
    Compute the cycle-2 evaporation temperature T34 from lift share.

    Parameters
    ----------
    lift_share : float
        Fraction of total lift handled by the lower cycle (0-1).
    T_source_in : float
        Source water inlet temperature [deg C].
    T_steam : float, optional
        Sink steam temperature [deg C]. If ``None``, falls back to
        ``T_STEAM_DEFAULT``.

    Returns
    -------
    float
        Evaporation temperature of cycle 2 (T34) [deg C].
    """
    T_steam_val = T_STEAM_DEFAULT if T_steam is None else T_steam
    return T_source_in + lift_share * (T_steam_val - T_source_in)
