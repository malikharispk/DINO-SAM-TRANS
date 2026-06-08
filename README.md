# DINO-SAM-TRANS

Foundation-model pipeline for zero-shot small roadway obstacle detection and obstacle-aware steering prediction.

## Main modules

1. **DINOv2 feature extraction**: frozen ViT features for road-surface representation.
2. **Road prototype anomaly scoring**: online k-means/EMA prototypes from the lower road region.
3. **SAM mask refinement**: positive and negative prompts from anomaly heatmaps.
4. **TCAT steering model**: temporal cross-attention for steering-angle prediction.

## Repository status

This is a clean research starter implementation. It is suitable for preparing a GitHub repository, reproducing the paper pipeline structure, and replacing placeholder dataset paths with your real dataset.

## Installation

```bash
git clone <your-repo-url>
cd DINO-SAM-TRANS
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Install external model repositories/checkpoints according to their licenses:

- DINOv2: https://github.com/facebookresearch/dinov2
- Segment Anything: https://github.com/facebookresearch/segment-anything
- MobileSAM: https://github.com/chaoningzhang/MobileSAM
- CARLA: https://github.com/carla-simulator/carla

## Dataset format

Expected structure:

```text
data/
  images/
    train/*.png
    val/*.png
    test/*.png
  masks/
    train/*.png
    val/*.png
    test/*.png
  steering.csv
  calibration/
    camera_lidar.yaml
```

`steering.csv` format:

```csv
image,steering,split,condition
000001.png,0.032,train,daytime
000002.png,-0.041,val,night
```

## Run zero-shot detection

```bash
python scripts/run_detection.py --config configs/default.yaml --image examples/example_road.png --out outputs
```

## Train TCAT steering module

```bash
python scripts/train_tcat.py --config configs/default.yaml
```

## Evaluate

```bash
python scripts/evaluate.py --config configs/default.yaml --pred outputs/pred_masks --gt data/masks/test
```

## License

Add your preferred license before public release. Check third-party model licenses before redistributing checkpoints.
