"""All tunables and architecture flags live here.
Set MODEL['spatial_bias']=False and MODEL['use_gate']=False when loading legacy Run 005 weights."""

CFG = dict(
    mode='synth_real',         # 'synth_bdd' | 'synth_real' (70% synth + 30% real IDD) | 'weak_nir'
    clear_dir=r'C:\dehaze\data\bdd_clear_day',
    epochs=15,                 # run 012: three extra epochs after warm-start from run 011 last
    ramp_epochs=5,             # weak_nir mode: ramps real-image loss weight 0 -> 0.7 over 5 epochs
    bs=16,
    lr=2e-5,
    wd=1e-2,
    ema=0.99,
    workers=2,
    seed=0,
    # Supervised clear-RGB settings (synth_bdd mode)
    id_prob=0.25,              # fraction of batch kept haze-free (beta=0, t_gt=1.0) to calibrate non-fog identity
    airlight_mode='mixed',     # 'warm' (IDD-AW pink/warm), 'neutral' (Run 004), or 'mixed' (50/50)
    lam_t=1.0,                 # direct L1 supervision on predicted transmission t
    synth_reg_cap=0.65,        # run 008: terminal t_loss/tv multiplier vs run 007
    synth_ramp_epochs=20,      # run 008: stretch regularizer ramp over epochs 1-20
    lam_edge=0.5,              # run 008: multi-scale gradient anchor on J vs clear RGB
    synth_frac=0.7,            # run 009/010: supervised synth share of each mixed batch
    lam_real_phys=0.1,         # run 011: real RGB physics reconstruction consistency
    lam_real_struct=0.0,       # run 011: disabled; NIR reflectance mismatch drove t to identity
    lam_real_t=0.3,            # run 012: fog-only calibrated DCP transmission target, active labels
    lam_real_dcp=0.03,         # run 012: lower dark-channel depth prior after is_fog fix
    init_from=r'C:\Users\asmit\Desktop\HPC_Local\dehaze\runs\011\last.pth',
    freeze_encoder=True,       # run 009/010: keep pretrained conv encoder fixed
    lam_gate=0.5,              # BCE weight if MODEL['use_gate'] is enabled
    # Physics / regularization weights
    lam_struct=2.0,
    lam_dcp=0.5,
    dcp_target=0.15,
    lam_chroma=0.25,           # neutral gray-world chroma guard (replaces contradictory brightness/tint anchors)
    lam_cons=1.0,
    lam_tv_t=1e-2,
)

FULL_EPOCHS = 60
STOP_AFTER = 6                 # early-stop guards active from epoch 7 (0-based index 6)

MODEL = dict(
    dim=48,
    spatial_bias=True,         # 3x3 depthwise conv in TBlock MLP for 2D spatial awareness (ONNX-safe)
    use_gate=False,            # optional pooled fog-probability gate on encoder features
    soft_clamp=False,          # smooth highlight/shadow roll-off at inference when True
)
