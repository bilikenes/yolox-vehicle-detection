# Vehicle YOLOX Training

Dataset:

```text
datasets/vehicles
  train2017
  val2017
  test2017
  annotations/instances_train2017.json
  annotations/instances_val2017.json
  annotations/instances_test2017.json
```

Experiment file:

```text
exps/vehicles/yolox_s_vehicle.py
```

## Environment

Create and activate a virtual environment:

```powershell
cd "D:\AI Projects\yolox-vehicle-detection"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
```

For a normal Windows install without NVIDIA CUDA:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-train.txt
pip install -v -e . --no-deps
```

For an NVIDIA CUDA machine, install the CUDA-specific PyTorch wheel from the official
PyTorch selector, then install the remaining requirements:

```powershell
pip install -r requirements-train.txt
pip install -v -e . --no-deps
```

`requirements.txt` includes ONNX export dependencies. They are not needed for
training and `onnx-simplifier==0.4.10` may fail on Windows with long path errors.
Use `--no-deps` for the editable install so `setup.py` does not pull those ONNX
dependencies back in.

## CUDA Training Command

Use this command on a machine where `torch.cuda.is_available()` is true:

```powershell
python tools/train.py -f exps/vehicles/yolox_s_vehicle.py -d 1 -b 8 --fp16
```

If VRAM is low, reduce the batch size:

```powershell
python tools/train.py -f exps/vehicles/yolox_s_vehicle.py -d 1 -b 4
```

## Evaluation

```powershell
python tools/eval.py -f exps/vehicles/yolox_s_vehicle.py -c YOLOX_outputs/yolox_s_vehicle/best_ckpt.pth -b 8 -d 1 --conf 0.001
```

## XPU Note

This checkout is based on upstream YOLOX, whose training path is CUDA-oriented.
The code uses `torch.cuda.*`, `.cuda()`, CUDA AMP, CUDA streams, and `nvidia-smi`
helpers in the training, prefetching, evaluator, and metric paths.

PyTorch exposes `torch.xpu` for Intel GPUs, but YOLOX does not support XPU
training out of the box. Running this project on Intel Arc requires an explicit
device-porting pass before training on `xpu:0`.
