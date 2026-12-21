from concordantmodes.options import Options

options_kwargs = {
    "cluster_profile": "sapelo2_hfslab",
    "program_c": "molpro",
    "program_b": "molpro",
    "program_a": "molpro",
    "energy_regex_a": r"\(T\) total energy\s+(\-\d+\.\d+)",
    "energy_regex_b": r"(?<!SCS-)MP2 total energy:?\s+(\-\d+\.\d+)",
    # Level C is read from the level-B (DispsB) outputs: the RHF reference energy.
    "energy_regex_c": r"!?Reference energy\s+(\-\d+\.\d+)",
    "cart_insert_c": 9,
    "cart_insert_b": 9,
    "cart_insert_a": 9,
    "coords": "Delocalized",
    "success_regex_a": r"Molpro calculation terminated",
    "success_regex_b": r"Molpro calculation terminated",
    "success_regex_c": r"Molpro calculation terminated",
    "off_diag": 3,
    "Omega_tol": 10.0,
}
options_obj = Options(**options_kwargs)

# 3. call Concordant Modes Program
from concordantmodes.cma import ConcordantModes

CMA_obj = ConcordantModes(options_obj)
CMA_obj.run()
