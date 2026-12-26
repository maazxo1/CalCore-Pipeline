<p align="center"><img src=".github/assets/logo.svg" width="96" alt="CalCore Pipeline logo"></p>
<h1 align="center">CalCore Pipeline</h1>
<p align="center">Six vision steps that turn a photo of dinner into grams, calories and macros.</p>

![Foods found by the trained detector](assets/val_batch0_pred.jpg)

Recognising a pizza is the easy half. The question that matters for nutrition is how much pizza, and a photo has no scale. This pipeline finds each food, cuts it out, names it, estimates how far away every pixel is, and uses that to work out a volume. Volume gives weight, and weight gives calories.

It is the server behind the [CalCore app](https://github.com/maazxo1/CalCore), and it also works on its own from the command line.

## <img src=".github/assets/how.svg" width="22" align="center" alt=""> The six steps

| Step | Model | What it adds |
|---|---|---|
| Find | YOLOv8l, trained here on 205 foods | A box around each item |
| Cut out | FastSAM | A pixel mask inside the box |
| Name | EfficientNetV2-L, with CLIP as backup | What the food is |
| Measure | Depth Anything V2 (metric) | How far away each pixel is |
| Fill | Voxel volume from mask and depth | Cubic centimetres, then grams |
| Look up | USDA FoodData Central | Calories, protein, fat, carbs |

EfficientNet knows 101 dishes well. When its confidence drops below 65%, CLIP takes over, because it can guess at foods it was never trained on.

Between the steps there are checks for the ways this goes wrong. Blurry photos are turned away, two boxes on the same food are merged, and every food has a sensible weight range so a bad depth map can't produce a two-kilo cupcake.

## <img src=".github/assets/results.svg" width="22" align="center" alt=""> How good is it?

| Model | Trained on | Result |
|---|---|---|
| Detector, YOLOv8l | 113,884 images, 205 classes, 30 epochs | mAP50 **0.551**, mAP50-95 0.405 |
| Classifier, EfficientNetV2-L | Food-101, 25 epochs | **90.0%** validation accuracy |

The detector's precision is 0.585 and its recall 0.515. In plain terms, it finds about half of the labelled foods in the validation photos, so check the list before you trust the total. Everything was trained on one RTX 4060, at about an hour per classifier epoch. On that card, one photo takes one to two seconds.

These scores cover finding and naming food. The weight estimates have not been measured against a kitchen scale, so read them as estimates.

<table>
<tr>
<td><img src="assets/BoxPR_curve.png" alt="Precision-recall curve"></td>
<td><img src="assets/BoxF1_curve.png" alt="F1 curve"></td>
<td><img src="assets/results.png" alt="Training curves"></td>
</tr>
</table>

## <img src=".github/assets/start.svg" width="22" align="center" alt=""> Run it

You need Python 3.10 or 3.11. An NVIDIA card with 8 GB makes it quick; without one it still works, slowly.

```bash
git clone --recurse-submodules https://github.com/maazxo1/CalCore-Pipeline.git
cd CalCore-Pipeline
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# install PyTorch first, using the command for your system from pytorch.org
pip install -r requirements.txt
pip install -e Depth-Anything-V2

cp .env.example .env              # add a free USDA API key
python scripts/download_weights.py
```

That script fetches the two models trained for this project (about 535 MB). FastSAM and Depth Anything belong to their own authors, so you download those two files yourself. [SETUP.md](SETUP.md) has the links and the longer walkthrough.

Then try a photo, or start the server:

```bash
python main.py samples/food.jpg
uvicorn api_server:app --host 0.0.0.0 --port 8000
```

## <img src=".github/assets/api.svg" width="22" align="center" alt=""> Using the API

```bash
curl -F "file=@dinner.jpg" http://localhost:8000/analyze
curl -F "files=@left.jpg" -F "files=@right.jpg" http://localhost:8000/analyze_multi
```

A shortened reply, to show the shape:

```json
{
  "success": true,
  "count": 1,
  "total_calories": 760,
  "food_items": [
    {
      "food_name": "pizza",
      "weight_g": 285,
      "confidence": 0.87,
      "nutrition": { "calories": 760, "protein_g": 32.1, "fat_g": 28.4, "carbs_g": 92.0 }
    }
  ]
}
```

`/health` reports whether the models are loaded, and `/docs` has the full interactive reference.

## <img src=".github/assets/config.svg" width="22" align="center" alt=""> Settings worth knowing

| Variable | In `.env.example` | What it changes |
|---|---|---|
| `USDA_API_KEY` | empty | Live nutrition lookups; there is an offline table without it |
| `CLASSIFIER_BACKEND` | `auto` | `auto`, `efficientnet` or `clip` |
| `EFFNET_FALLBACK_THRESHOLD` | `0.65` | When CLIP takes over |
| `YOLO_CONF` | `0.10` | Lower finds more food, and more things that aren't food |
| `GPU_CONCURRENCY` | `1` | Raise it only with more than 12 GB of video memory |

## <img src=".github/assets/map.svg" width="22" align="center" alt=""> Finding your way around

| Path | What is in it |
|---|---|
| `main.py`, `api_server.py` | Command line and web server |
| `core/` | One file per step, plus the blur check and weight limits |
| `data/` | 160 foods with densities and typical weights, and nutrition tables |
| `scripts/` | Weight downloads and the detector training runs |

Built on [YOLOv8](https://github.com/ultralytics/ultralytics), [FastSAM](https://github.com/CASIA-IVA-Lab/FastSAM), [timm](https://github.com/huggingface/pytorch-image-models), [CLIP](https://github.com/openai/CLIP), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) and [USDA FoodData Central](https://fdc.nal.usda.gov). Each keeps its own licence.
