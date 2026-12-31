from concordantmodes.options import Options

options_kwargs = {
    "cluster_profile": "sapelo2_hfslab",
    "program_c": "molpro",
    "program_b": "molpro",
    "program_a": "molpro",
    "energy_regex_a": r"\(T\) total energy\s+(\-\d+\.\d+)",
    "energy_regex_b": r"!MP2 total energy\s*\s+(\-\d+\.\d+)",
    "energy_regex_c": r"!?Reference energy\s*\s+(\-\d+\.\d+)",
    "cart_insert_c": 7,
    "cart_insert_b": 7,
    "cart_insert_a": 7,
    "coords": "Delocalized",
    "success_regex_a": r"Molpro calculation terminated",
    "success_regex_b": r"Molpro calculation terminated",
    "success_regex_c": r"Molpro calculation terminated",
    # "symmetry": True was never a CMA option and had no effect;
    # use "molsym_symmetry": True to turn symmetry on.
    "autosalcs": True,
    "off_diag": 3,
    "Omega_tol": 10.0,
}
options_obj = Options(**options_kwargs)

# 3. call Concordant Modes Program
from concordantmodes.cma import ConcordantModes

CMA_obj = ConcordantModes(options_obj)
CMA_obj.run()
