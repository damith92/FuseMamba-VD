# Creating and pushing the GitHub repository

From a terminal on your laptop:

```bash
unzip FuseMamba-VD.zip
cd FuseMamba-VD

git init
git add .
git commit -m "Initial FuseMamba-VD release"
```

Create an empty repository named `FuseMamba-VD` in your GitHub account, without adding a README, `.gitignore`, or license from the GitHub UI. Then connect and push:

```bash
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/FuseMamba-VD.git
git push -u origin main
```

If you prefer SSH:

```bash
git remote set-url origin git@github.com:<YOUR_USERNAME>/FuseMamba-VD.git
git push -u origin main
```


## After cloning on a training machine

Install the project dependencies before training/evaluation:

```bash
conda create -n fusemamba-vd python=3.10 -y
conda activate fusemamba-vd
pip install torch torchvision torchaudio
pip install -r requirements.txt
bash scripts/install_videomamba_mamba.sh
```

The installer clones OpenGVLab/VideoMamba into `third_party/VideoMamba/` and installs its bundled `causal-conv1d` and `mamba` forks. That folder is intentionally ignored by Git. Do not replace it with `pip install mamba-ssm`, because the PyPI package does not include VideoMamba's `bimamba` support.

Pretrained model weights are hosted outside Git because they are large. The current release links are already wired into `MODEL_ZOO.md`, `README.md`, and `scripts/download_weights.sh`:

- Combined dataset checkpoint: https://drive.google.com/file/d/1PfTNAoJs9vyYoYxGybPCTmXitp2U-kaT/view?usp=sharing
- DVD checkpoint: https://drive.google.com/file/d/1iyoT7J_1THiP9eGHlQn7aSh-PRF4n44h/view?usp=sharing

After cloning the repository, users can download both checkpoints with:

```bash
bash scripts/download_weights.sh
```

Make sure the Google Drive sharing settings remain set to "Anyone with the link can view" so that the downloader can access the files.
