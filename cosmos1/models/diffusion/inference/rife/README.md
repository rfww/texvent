# RIFE HD v3.6 for Texvent

This directory contains the frame interpolation code used by `event_simu_fast.py` and `event_simu.py`. It is adapted from [ECCV2022-RIFE](https://github.com/hzwer/ECCV2022-RIFE). See [LICENSE](LICENSE) for the upstream code license.

Run from the Texvent repository root with PyTorch, NumPy, OpenCV and tqdm installed.

```bash
python cosmos1/models/diffusion/inference/event_simu_fast.py input.mp4 outputs/events --rife-dir cosmos1/models/diffusion/inference/rife --rife-precision fp32
```

FP32 works on CPU and CUDA. Fast also supports `--rife-precision amp` on CUDA. Choose a fresh output directory for each run.

The simulator loads `train_log/IFNet_HDv3.py` directly. It uses `model/warplayer.py` to warp the input images. Keep the directory name `rife` and the relative paths intact.

The original HD v3.6 checkpoint is `train_log/flownet.pkl`. If it is missing, extract only that file from the [upstream HD archive](https://drive.google.com/file/d/1APIzVeI-4ZZCEuIRE1m6WYfSCaOsi_7_/view?usp=sharing). Its SHA-256 is `fe854fc8996547c953f732aaa3b78cae76cc0a12833ae856ea0749c4c570d7d8`.

## Reference

Zhewei Huang, Tianyuan Zhang, Wen Heng, Boxin Shi and Shuchang Zhou. *Real-Time Intermediate Flow Estimation for Video Frame Interpolation*. ECCV 2022.
