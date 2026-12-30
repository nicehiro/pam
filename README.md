# Proprioceptive Action Models (PAM)

Official implementation of **Proprioceptive Sketches as Long-Horizon Intent for Generative Action Policies** (ICLR 2027).

```bash
git clone --recurse-submodules https://github.com/nicehiro/pam.git
cd pam
hf download fywang/PAM-models --local-dir ./checkpoints
```

## PAM-DP (Push-T)

**Setup & Dataset**

```bash
conda env create -f pam_dp/conda_environment.yaml
conda activate pam-dp
pip install -e pam_dp --no-deps

mkdir -p pam_dp/data && cd pam_dp/data
curl -L https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip -o pusht.zip
unzip pusht.zip && rm pusht.zip
cd ../..
```

**Evaluation**

```bash
python pam_dp/eval.py -c checkpoints/pusht-state -o outputs/pusht_state --seed 42
python pam_dp/eval.py -c checkpoints/pusht-image -o outputs/pusht_image --seed 42
```

**Training**

```bash
cd pam_dp
python train.py --config-name=train_pusht_state_sketch_df_ddpm100_paperhp
python train.py --config-name=train_pusht_sketch_df_ddpm100_paperhp
```

## PAM-VLA (LIBERO-10)

**Setup**

```bash
cd pam_vla && uv sync && cd ..
export PAM_LIBERO_DATASET_ROOT=/path/to/libero/datasets
```

**Evaluation**

```bash
pam_vla/.venv/bin/torchrun --standalone --nproc_per_node=2 pam_vla/eval.py \
  -c checkpoints/libero-10 -o outputs/libero10_s4 --seed 42

pam_vla/.venv/bin/torchrun --standalone --nproc_per_node=2 pam_vla/eval.py \
  -c checkpoints/libero-10 -o outputs/libero10_s12 --seed 42 --steps 12 --lead 0.125
```

**Training**

```bash
bash pam_vla/scripts/run_pam_libero10.sh devices=2 seed=42
```

## Citation

```bibtex
@inproceedings{wang2027pam,
  title     = {Proprioceptive Sketches as Long-Horizon Intent for Generative Action Policies},
  author    = {Wang, Fangyuan and Huang, Songhao and Sun, Haoxiang and Lyu, Shipeng and He, Chengyang and Duan, Anqing and Zhou, Peng and Navarro-Alarcon, David},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgements

Built on [Diffusion Policy](https://github.com/real-stanford/diffusion_policy), [B-spline Policy](https://b-spline-policy.github.io/), [FLOWER VLA](https://github.com/intuitive-robots/flower_vla_calvin), and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
