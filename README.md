# Automated Exergoeconomic Analysis of Cascaded High-Temperature Heat Pumps

Source code and result data of the article *"Automated exergoeconomic
screening of a cascade high-temperature heat pump for industrial steam
generation"*.

The pipeline simulates cascade high-temperature heat pumps (HTHP) for
saturated-steam generation with [TESPy](https://github.com/oemof/tespy),
performs the exergy and exergoeconomic analyses with
[ExerPy](https://github.com/oemof/exerpy), and compares the specific product
cost with a natural-gas heater reference that includes the CO2 costs.

## System description

The HTHP consists of two vapour-compression cycles coupled through an
intermediate heat exchanger (IHX):

- **Cycle 1 (lower)** absorbs heat from a source water stream and rejects it
  to cycle 2.
- **Cycle 2 (upper)** generates saturated steam.

The **lift share** LS is the fraction of the total temperature lift handled
by the lower cycle. It sets the evaporation temperature of cycle 2:

```
T34 = T_source_in + LS * (T_steam - T_source_in)
```

| Cycle 1 fluids | Cycle 2 fluids |
|----------------|----------------|
| R290, R1270, R717 | R600a, R600 |

Boundary conditions:

- Source water: inlet 20–60 °C, mass flow 15 kg/s (outlet temperature free).
- Sink: saturated steam at 100, 110 and 120 °C, steam mass flow 0.5 kg/s
  (heating capacity ≈ 1.1 MW).
- Pinch temperature difference 5 K, no pressure drops.
- Compressor isentropic efficiency 0.80, motor efficiency 0.95
  (Ommen et al. 2015, Table 1).

## Installation

Requires **Python 3.14**. Create a virtual environment and install the pinned
dependencies:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins exact versions (notably `tespy==0.12.2`,
`exerpy==0.2.2` and `CoolProp==8.1.0`) so that the published results are
reproduced.

## Reproducing the results

```bash
python main.py
```

runs the full pipeline for the three steam temperatures and writes all data
and figures to `results/` (about 5 min on a laptop). The figures and tables
of the article correspond to the following files:

| Article | File |
|---------|------|
| Fig. 2: COP | `results/case_steam_110/plots/COP_heatmap.pdf` |
| Fig. 3: exergetic efficiency | `results/case_steam_110/plots/epsilon_heatmap.pdf` |
| Fig. 4: exergy destruction per component | `results/case_steam_110/plots/ED_components_breakdown_per_design.pdf` |
| Fig. 5: TCI per kW | `results/case_steam_110/plots/TCI_per_kW_heatmap.pdf` |
| Fig. 6: capital and O&M cost rates | `results/case_steam_110/plots/z_components_breakdown_per_design.pdf` |
| Fig. 7: LCOH | `results/case_steam_110/plots/LCOH_heatmap.pdf` |
| Fig. 8: specific product cost | `results/case_steam_110/plots/cP_heatmap.pdf` |
| Fig. 9: C_D + Z per component | `results/case_steam_110/plots/CDZ_components_breakdown_per_design.pdf` |
| Fig. 10: c_P over source and steam temperature | `results/case_steam_compare/cP_heatmap_Tsrc_Tsteam.pdf` |
| Fig. 11: electricity and gas prices | `results/case_steam_110/plots/price_sensitivity_2d.pdf` |
| Fig. 12: full-load hours and electricity price | `results/case_steam_compare/sensitivity_FLH_cel.pdf` |
| Fig. 13: exergy balance | `results/case_steam_110/plots/exergy_balance_breakdown_per_design.pdf` |
| Fig. 14: lift-share criteria | `results/case_steam_110/plots/LS_choice_agreement.pdf` |
| Fig. 15: log(p)-h diagram | `results/case_steam_110/designs/R717_R600/LS50_Tsrc60/logph_diagram.pdf` |
| Tables 6 and 7 | `exergoeco_components.csv`, `exergoeco_connections_material.csv` in `results/case_steam_110/designs/R717_R600/LS50_Tsrc60/` |
| Table 8 (Q_H, COP, ε, Z, c_P) | `results/case_steam_<T>/data/economics_base.csv` (R717/R600, LS = 0.5, T_src = 60 °C) |
| Gas heater reference | `results/case_steam_<T>/gas_heater/exergy_summary.csv` |

## Usage

```bash
python main.py --t-steam 110                 # one steam temperature only
python main.py --skip-screen                 # reuse the cached screening
python main.py --skip-economics              # reuse the cached economics
python main.py --skip-export                 # skip the per-design exports
python main.py --only-plots                  # redraw the figures from cached data
python main.py --design R717 R600 0.50 60    # one design: f1 f2 LS T_src (110 °C)
python main.py --list-designs                # feasible designs at 110 °C, sorted by c_P
```

After a change of an economic parameter in `config.py`, `python main.py
--skip-screen` updates all results.

A single design can also be evaluated from Python:

```python
from config import BASE_E1_C, BASE_FULL_LOAD_HOURS, lift_share_to_T34
from economics import run_economics
from models import simulate_hthp

sim = simulate_hthp(
    "R717", "R600",
    T_evap_c2_override=lift_share_to_T34(0.50, 60, T_steam=110),
    T_source_in_override=60,
    T_steam_override=110,
    source_mode="fixed_mass_flow",
)
eco = run_economics(sim, BASE_FULL_LOAD_HOURS, BASE_E1_C / 10)   # price in ct/kWh
print(f"COP = {sim['COP']:.2f}, c_P = {eco['c_P']:.1f} EUR/GJ")
# COP = 3.06, c_P = 91.4 EUR/GJ
```

## Configuration

All parameters are set in [config.py](config.py). Prices refer to the first
half of 2026 and exclude VAT and recoverable taxes.

| Parameter | Value | Description |
|-----------|-------|-------------|
| `FLUIDS_C1`, `FLUIDS_C2` | R290, R1270, R717 / R600a, R600 | Lower- and upper-cycle fluids |
| `LIFT_SHARE_RANGE` | 0.30–0.70 | Lift shares of the screening (economics: 0.30–0.50) |
| `T_SOURCE_IN_RANGE` | 20–60 °C | Source water inlet temperatures |
| `T_STEAMS_TO_RUN` | 100, 110, 120 °C | Steam temperatures |
| `M_STEAM` | 0.5 kg/s | Steam mass flow |
| `BASE_FULL_LOAD_HOURS` | 7500 h/a | Annual full-load hours |
| `BASE_E1_C` | 146 EUR/MWh | Electricity price, industry 20–70 GWh/a (BDEW 2026) |
| `GAS_PRICE_HS` | 48.2 EUR/MWh | Natural-gas price per MWh of higher heating value, industry 28–278 GWh/a, incl. energy tax (BDEW 2026; EnergieStG) |
| `BASE_GAS_C` | 53.5 EUR/MWh | Natural-gas price per MWh of lower heating value (`GAS_PRICE_HS * HS_TO_HI`), used by the model |
| `BASE_CO2_PRICE` | 65 EUR/t | National CO2 price 2026 (BEHG, DEHSt); 0 excludes the CO2 costs |
| `I_EFF`, `N_YEARS` | 10 %/a, 20 a | Effective discount rate and plant lifetime |
| `R_N_OM` | 2.0 %/a | O&M and general cost escalation |
| `R_N_EL`, `R_N_GAS` | 3.7 %/a, 3.0 %/a | Price escalation, average 2010–2025 (BDEW 2026) |
| `R_N_CO2` | 11.8 %/a | CO2 price escalation (UBA projections 2026) |
| `E1_C_RANGE` | 100–200 EUR/MWh | Electricity-price sweep |

## Method

- **`models.py`** — `simulate_hthp` builds and solves the TESPy network of
  the cascade, runs the ExerPy exergy analysis and returns the performance,
  the sizing data (volume flow rates, shaft powers, heat-exchanger areas) and
  the state points. `simulate_gas_heater` models the gas heater (combustion
  chamber and heat exchanger, chemical exergy after Ahrendts) and returns the
  CO2 mass flow.
- **`calculate_heatexchanger_area.py`** — section-wise heat-exchanger areas
  with phase-dependent heat-transfer coefficients.
- **`economics.py`** — purchased-equipment cost correlations of Ommen et al.
  (2015), escalated from 2013 to 2026 (CEPCI to 2024, then 2 %/a); total
  capital investment TCI = 4.16 · PEC; cost rates by the total revenue
  requirement method with end-of-year levelization factors (CELF); cost
  balances solved by ExerPy. The gas heater has no capital cost (existing
  burner); its fuel costs include the CO2 costs.
- **`case_steam.py`, `screen_cascade.py`, `enrich_screen.py`** — screening of
  150 designs per steam temperature (6 fluid pairs × 5 source temperatures ×
  5 lift shares). Only thermodynamically infeasible designs are excluded; the
  compressor envelopes of Ommen et al. (2015) are recorded for information.
- **`case_steam_economics.py`** — exergoeconomic analysis of all feasible
  designs with LS = 0.30–0.50, sensitivities to the electricity price and the
  full-load hours, and the gas heater reference.
- **`export_design_details.py`** — per-design state points, component data,
  exergoeconomic tables, Q-T and log(p)-h diagrams.
- **`plots.py`**, **`common.py`** — figures and shared plotting helpers.
- **`main.py`** — runs the six stages for each steam temperature: screening,
  enrichment, economics, per-design export, figures, and the figures across
  the steam temperatures.

## Output structure

Every figure is written twice: `<name>.pdf` (as in the article) and
`<name>_titled.pdf` (with a descriptive title).

```
results/
├── case_steam_<T>/                       T = 100, 110, 120 °C
│   ├── case_steam_<T>.csv                screening (150 designs)
│   ├── case_steam_<T>_enriched.csv       + saturation temperatures
│   ├── case_steam_<T>_sorted.csv         sorted by status and COP
│   ├── case_steam_<T>_per_pair.csv       sorted by fluid pair
│   ├── data/
│   │   ├── economics_base.csv            one row per feasible design
│   │   ├── economics_tci_breakdown.csv   TCI per component
│   │   ├── economics_sensitivity_e1.csv  c_P vs electricity price
│   │   └── economics_sensitivity_FLH.csv c_P vs full-load hours
│   ├── gas_heater/                       gas heater reference
│   ├── designs/<F1>_<F2>/LS<pct>_Tsrc<T>/
│   │   ├── connections.csv, components.csv
│   │   ├── exergoeco_components.csv
│   │   ├── exergoeco_connections_material.csv
│   │   ├── exergoeco_connections_nonmat.csv
│   │   └── qt_diagram.pdf, logph_diagram.pdf
│   └── plots/                            heatmaps, breakdowns, sensitivities
└── case_steam_compare/                   figures across the steam temperatures
```

## Citation

If you use this code or data, please cite the article and the software
archive:

> S. Tomasinelli, F. Witte, F. Petrakopoulou. Automated exergoeconomic
> screening of a cascade high-temperature heat pump for industrial steam
> generation (under review).

> Software archive: https://doi.org/10.5281/zenodo.20613127

## License

MIT, see [LICENSE](LICENSE).
