"""Every file location used by the scripts, relative to the repository root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "base.yaml"
FROZEN = ROOT / "configs" / "frozen_params.json"
MODELS = ROOT / "results" / "models"
GAT = MODELS / "gat_v3.pt"
EXPERT = MODELS / "expert_data.npz"
RAW = ROOT / "results" / "raw"
TABLES = ROOT / "results" / "tables"
EXTRA = ROOT / "results" / "extra"
DEV = RAW / "development"

# which folder of results/raw/ each run belongs to (by name prefix); see results/README.md
_GROUPS = [("A_oeclbf_earlier", "attribution"), ("A_oeclbf", "main"), ("F_final", "main"),
           ("L_", "attribution"), ("H1_", "attribution"), ("H2_", "attribution"), ("H3_", "attribution"),
           ("R_", "attribution"), ("P_unison", "attribution"),
           ("D_", "deadlock"), ("T6_", "deadlock"), ("X_", "sharing"), ("T4_", "sharing"),
           ("T5_", "sensitivity"), ("T7_", "update_time"), ("T8_", "noise"), ("C_clean", "development")]


def run_path(name, partial=False):
    """Path of the per-episode log of run `name` (created folders included)."""
    group = next((g for p, g in _GROUPS if name.startswith(p)), "other")
    d = RAW / group
    d.mkdir(parents=True, exist_ok=True)
    return d / (name + (".partial.jsonl" if partial else ".jsonl"))
