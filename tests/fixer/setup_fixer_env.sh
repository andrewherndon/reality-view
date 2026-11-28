#!/bin/bash
# Fixer inference/training env on the PyTorch DLAMI without NGC (see tests/fixer/README.md)
set -e
export PATH=/opt/pytorch/bin:/usr/local/cuda/bin:$PATH
cd ~ && (test -d Fixer || git clone -q --depth 1 https://github.com/nv-tlabs/Fixer)
python -c "from huggingface_hub import snapshot_download; snapshot_download('nvidia/Fixer', local_dir='Fixer/models')"
sudo ln -sfn ~/Fixer /work
python -m venv ~/fixerenv && echo /opt/pytorch/lib/python3.12/site-packages > ~/fixerenv/lib/python3.12/site-packages/opt_pytorch.pth
P=~/fixerenv/bin/pip
$P install -q setuptools
$P download -q --no-deps cosmos-predict2==1.0.9 -d /tmp/cp2 && $P install -q --no-deps /tmp/cp2/cosmos_predict2-1.0.9-py3-none-any.whl
$P install -q lpips natsort loguru git+https://github.com/openai/CLIP.git vision-aided-loss "torchmetrics[image]"
$P install -q --no-deps hydra-core==1.3.2 antlr4-python3-runtime==4.9.3 omegaconf fvcore==0.1.5.post20221221 iopath==0.1.10 \
  yacs portalocker tabulate mediapy==1.2.2 webdataset==0.2.111 braceexpand scikit-image==0.25.2 tifffile lazy_loader \
  nltk==3.9.1 better-profanity==0.7.0 megatron-core==0.10.0 termcolor qwen_vl_utils attrs pyyaml
SP=~/fixerenv/lib/python3.12/site-packages
sed -i "s#^from transformer_engine.pytorch.attention import DotProductAttention, apply_rotary_pos_emb#from transformer_engine.pytorch.attention import DotProductAttention\ntry:\n    from transformer_engine.pytorch.attention import apply_rotary_pos_emb\nexcept ImportError:\n    from transformer_engine.pytorch.attention.rope import apply_rotary_pos_emb#" $SP/cosmos_predict2/models/text2image_dit.py
sed -i "s/^assert is_flash_attn_2_available().*/pass  # Fixer: Qwen VL text encoder unused/" $SP/imaginaire/networks/qwen2_5_vl.py
cd ~/Fixer/src
for i in $(seq 1 15); do
  m=$(~/fixerenv/bin/python -c "import pix2pix_turbo_nocond_cosmos_base_faster_tokenizer" 2>&1 | grep -o "No module named [^ ]*" | head -1 | sed "s/No module named //; s/[\x27\"]//g; s/\..*//")
  [ -z "$m" ] && break; case $m in hydra) m=hydra-core;; cv2) m=opencv-python-headless;; yaml) m=pyyaml;; attr) m=attrs;; esac
  echo "installing $m"; $P install -q --no-deps $m
done
~/fixerenv/bin/python -c "import pix2pix_turbo_nocond_cosmos_base_faster_tokenizer, lpips; print('FIXER_ENV_OK')"
