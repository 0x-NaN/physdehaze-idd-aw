"""EDITABLE by the agent: all tunables live here.
Defaults = hpc-idd_ef1a27.ipynb cell 4 (CFG + STOP_AFTER). That cell has NEVER been executed, so the first local run is its first real test."""
CFG = dict(
    epochs=25,          # notebook value; run_exp.py default
    ramp_epochs=5,      # notebook value: real-image loss weight ramps 0 -> 0.7 over 5 epochs
    bs=16,              # notebook value. 8 GB card: run `python check.py --mem`; if 16 is not safe, use the recommended value and log it
    lr=2e-4, wd=1e-2, ema=0.99, workers=2, seed=0,
    lam_struct=2.0, lam_dcp=0.5, dcp_target=0.15, lam_anchor=0.2, lam_color=1.0, lam_cons=1.0, lam_tv_t=1e-2,
    lam_weather=0.5, weather_fog_target=0.85,   # exp 002: keep t~1 on non-FOG, allow t<=0.85 on FOG
)
FULL_EPOCHS = 60        # `run_exp.py "..." --full` (long run, only after a valid short run)
STOP_AFTER = 6          # notebook value: early-stop guards active from epoch 7 (0-based index 6)
MODEL = dict(dim=48)
