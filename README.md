# Automated Plant Disease Detection (LeafCheck)

Upload a leaf photo and get the disease, confidence, a Grad-CAM heatmap and a suggested action.

**Live app:** https://plant-app-8pu8vadibeeqn7ww9sqp34.streamlit.app

## Results (3,096 test images)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Baseline CNN | 0.643 | 0.616 |
| EfficientNetB0 | 0.922 | 0.916 |

## Dataset and preprocessing

[PlantVillage on Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease): 15 classes (tomato, potato, bell pepper), 20,638 images.
Images are resized to 224 x 224. The split is stratified, 70/15/15, with seed 42.
Training images are randomly flipped, rotated, zoomed and brightness-adjusted.
The baseline scales pixels to 0-1; EfficientNet scales them internally.

## Training

A GPU is recommended. The reported results come from the Colab notebook; these scripts contain the same steps.

```bash
pip install -r requirements.txt pandas scikit-learn
python preprocess.py --data path/to/PlantVillage
python train.py
python evaluate.py
```

## Run the app

Use Python 3.12.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app downloads the trained model from this repository's `v1` release.
Open **Detect**, upload a single leaf on a plain background, and read the result.

## Limitations

Tested only on clean single-leaf photos, not field photos. Only 15 classes, with no "not a leaf" option.
This is a student project, not a confirmed diagnosis.
