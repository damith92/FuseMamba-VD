# Model zoo

The released FuseMamba-VD checkpoints are hosted externally and should be placed under `pretrained/`.

| Model | Dataset | Download | Local filename | Top-1 |
|---|---|---|---|---:|
| FuseMamba-VD-Middle | Combined RWF-2000 + RLVS + SURV + VioPeru | [Google Drive](https://drive.google.com/file/d/1PfTNAoJs9vyYoYxGybPCTmXitp2U-kaT/view?usp=sharing) | `pretrained/fusemamba_vd_combined.pth` | 95.85 |
| FuseMamba-VD-Middle | DVD | [Google Drive](https://drive.google.com/file/d/1iyoT7J_1THiP9eGHlQn7aSh-PRF4n44h/view?usp=sharing) | `pretrained/fusemamba_vd_dvd.pth` | 74.13 |

Download both checkpoints:

```bash
bash scripts/download_weights.sh
```

The downloader uses `gdown` for Google Drive links. `gdown` is included in `requirements.txt`.

Evaluation:

```bash
CHECKPOINT=pretrained/fusemamba_vd_combined.pth bash scripts/test_combined.sh
CHECKPOINT=pretrained/fusemamba_vd_dvd.pth bash scripts/test_dvd.sh
```

To mirror the files elsewhere, keep the same local filenames or override the URLs:

```bash
COMBINED_URL="https://your-mirror/fusemamba_vd_combined.pth" \
DVD_URL="https://your-mirror/fusemamba_vd_dvd.pth" \
bash scripts/download_weights.sh --force
```
