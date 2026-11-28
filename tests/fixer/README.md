# Fixer on A (2026-11-28)

NVIDIA Fixer (Cosmos-Predict2 0.6B, single-step; successor of Difix), zero-shot, on A's chase frames (stages 1–4).
NGC container needs an NGC login → installed from source on the L4 instead (`~/fixerenv` layered on /opt/pytorch):
`cosmos-predict2==1.0.9 --no-deps` + its runtime deps installed one by one with `--no-deps`; two patches inside
site-packages: `cosmos_predict2/models/text2image_dit.py` (TE ≥ 2 moved `apply_rotary_pos_emb` to `attention.rope`)
and `imaginaire/networks/qwen2_5_vl.py` (import-time `flash_attn` assert for a VLM text encoder Fixer never uses).
Weights at `/work/models` (symlink to ~/Fixer). Run:

    cd ~/Fixer/src && PATH=/opt/pytorch/bin:$PATH ~/fixerenv/bin/python inference_pretrained_model.py \
      --model /work/models/pretrained/pretrained_fixer.pkl --input IN --output OUT --timestep 250 --batch_size 1
