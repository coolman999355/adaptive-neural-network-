# ThinkTwice

**An adaptive neural network execution engine: it only runs a bigger model when the smaller one is unsure.**

> 🚧 Work in progress. Tested on a desktop CPU and GPU. Raspberry Pi 4 is next.

## How it works

```text
Input image
    |
    v
  nano ----- confident? ----- yes --> prediction
    | no
    v
  small ---- confident? ----- yes --> prediction
    | no
    v
  medium -------------------------> prediction
```

All three are YOLO26 classifiers trained on CIFAR-100. The confidence thresholds are chosen on validation images.

## Results

Test set of 10,000 images, one image at a time, one run per device.

| Method | Accuracy | i7-10700K CPU | RTX 4070 GPU |
|---|---|---|---|
| nano | 82.1% | 8.08 ms | 6.92 ms |
| small | 85.10% | 12.60 ms | 6.96 ms |
| medium | 85.71% | 25.58 ms | 8.09 ms |
| nano → small | 84.44% | 10.41 ms | 8.21 ms |
| **nano → small → medium** | **86.35%** | **14.80 ms** | **10.02 ms** |

- **On CPU**, the three-model cascade beats medium alone on accuracy and is about 42% faster.
- **It is slower than small alone** (by 2.20 ms on CPU), but 1.25 points more accurate.
- **On GPU**, the cascades are slower than every single model. Use them there only if the extra accuracy is worth it.

Times are calculated from each model's average time and how often it is used.

## Getting started

```bash
pip install ultralytics psutil
```

1. Train the models with the training script. It splits CIFAR-100 into 45,000 training, 5,000 validation and 10,000 test images.
2. Set the three `best.pt` paths and the device in `thinktwice/config.py`.
3. Run these from the project root:

```bash
python thinktwice/evaluate.py
python thinktwice/predict.py path/to/image.png 15
```

`evaluate.py` compares all methods and writes `results.json`. `predict.py` classifies one image, with an optional time limit in milliseconds.

**Note:** `predict.py` currently uses only nano → small, with latency and free-memory checks. The three-model cascade runs in `evaluate.py`.

## Roadmap

- [x] Train nano, small and medium models
- [x] Compare adaptive and single-model inference
- [x] Confidence-based switching
- [x] Latency and memory checks (nano → small)
- [x ] Add medium to `predict.py`
- [ ] Repeat timing runs
- [ ] Test on Raspberry Pi 4
- [ ] Measure memory and power use
- [ ] Try a C++ engine

## Built with

Python, PyTorch and Ultralytics YOLO26.

## License

To be determined.
