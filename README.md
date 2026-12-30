# Arabian Jasmine Leaf Condition Screening and Agricultural Advisory

A Flask prototype for screening Arabian Jasmine (*Jasminum sambac*) leaves. It provides an eight-class condition match, Kannada/English results and guided chat, conservative next steps, confidence display, and local detection history.

## Clone the repository

Keras model files are stored with Git LFS. Install Git LFS before cloning, then run `git lfs install`. If you already cloned the repository without the source model, run `git lfs pull`.

## Prepare the Arabian Jasmine model

The app's Jasmine model is trained from the [Arabian Jasmine Leaf Condition Dataset (AJLCD-2025)](https://data.mendeley.com/datasets/nwdzwk89zs/1), which contains 6,315 images in eight classes. The dataset download is about 2.14 GiB and requires an internet connection.

1. Install Python 3.10 or 3.11 and create an environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Ensure `models/plant_disease_recog_model_pwp.keras` is present; Git LFS downloads it when cloning with Git LFS installed. This is the EfficientNetB4 transfer-learning source model.
4. Run `python train_arabian_jasmine.py`. The script downloads the dataset into the ignored `data/arabian_jasmine/` directory, fine-tunes an eight-class model, and saves `models/arabian_jasmine_model.keras`.
5. To only download the images, run `python train_arabian_jasmine.py --download-only`. Rerunning training reuses complete downloads.

The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0). Cite: Rokonozzaman Ayon et al., *Arabian Jasmine Leaf Condition Dataset (AJLCD-2025)*, Mendeley Data, DOI: [10.17632/nwdzwk89zs.1](https://doi.org/10.17632/nwdzwk89zs.1). The source dataset names one class `Cholorosis`; the training script maps that spelling to `Chlorosis`.

## Train the ViT replacement model

The downloaded ViT package provides a PyTorch Vision Transformer and training helpers. It is not a trained model, so an exported `.pth` file must be generated before the app can use it:

1. Install the requirements, including PyTorch and torchvision.
2. For an NVIDIA GPU on Windows, install CUDA-enabled PyTorch after the requirements: `python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`.
3. Run `python train_vit_arabian_jasmine.py`. Use `--small --batch-size 4` on GPUs with 4 GiB VRAM.
4. The script saves `vit_training_model/vit_arabian_jasmine_model.pth`, `vit_training_model/vit_arabian_jasmine_classes.json`, and `vit_training_model/vit_arabian_jasmine_config.json`.

The app prefers the ViT checkpoint when it exists. Until ViT training is completed, it can temporarily fall back to `models/arabian_jasmine_model.keras`. Set `ARABIAN_JASMINE_VIT_MODEL_PATH` or `ARABIAN_JASMINE_MODEL_PATH` to override model locations.

## Run locally

After training, run `python app.py` and open `http://127.0.0.1:5000`. Set `ARABIAN_JASMINE_MODEL_PATH` if the trained model is stored elsewhere. The app intentionally does not fall back to the old 39-class PlantVillage model.

TensorFlow may require a compatible platform build.

## Deploy on Render

The root `render.yaml` defines a Git-connected Render web service. Push the repository to GitHub, sign in to Render, choose **New → Blueprint**, and select this repository. Render installs `requirements-render.txt` (including CPU-only PyTorch wheels), runs the Flask app with Gunicorn, and generates a `SECRET_KEY`. The trained ViT checkpoint is included in the repository.

The Blueprint uses Render's free plan. Free web services can sleep when idle, have limited memory, and use an ephemeral filesystem; detection history may be lost after a restart. If the service exceeds its memory limit while loading or running the model, upgrade its compute plan in Render. For persistent history, configure a persistent disk or external database before relying on it.

## Install on a phone or computer

The app is an installable Progressive Web App (PWA). Serve it from an HTTPS URL; browsers allow `http://localhost` for testing on the same computer, but a phone cannot reach that computer-only address.

- iPhone: open the HTTPS URL in Safari, tap Share, then Add to Home Screen.
- Android: open the HTTPS URL in Chrome, tap the menu, then Install app or Add to Home screen.
- Windows/macOS/Linux: open the HTTPS URL in Chrome or Edge and use the install icon in the address bar or choose Install app from the browser menu.

The app must be deployed to an HTTPS host before phone installation is available. The service worker caches the app's static interface and provides an offline page, but image screening, chat, and detection history require the Flask server and a trained model to be reachable. For a public deployment, set a strong `SECRET_KEY`.

## Model and data notes

- Architecture: EfficientNetB4 feature extractor with an eight-class output head trained on AJLCD-2025.
- Classes: Anthracnose, Chlorosis, Dried Leaf, Healthy, Initial Stage, Leaf Blight, Leaf Spot, and Pest Damage. “Initial Stage” is the dataset's broad label, not a diagnosis of a specific disease.
- Input: RGB image resized to 160×160. The model and app use pixel values in the 0–255 range.
- The dataset was collected in Bangladesh and contains processed leaf images with white backgrounds; use a clear leaf photo against a plain light background for a closer match. Accuracy on these images does not guarantee performance on other cultivars, locations, cameras, or field conditions; confirm results with a local horticulture expert.
- The eight-class model classifies Arabian Jasmine leaf conditions; it is not trained to identify plant species and may match a non-Jasmine leaf. Upload Jasmine leaves only. Reliable rejection of other species requires labeled non-Jasmine examples and a separate species-validation model.
- Images are processed in memory and not saved. SQLite stores the original filename, predicted class, confidence, and timestamp in `history.sqlite3`.
- The result screen has an English/Kannada switch that preserves the latest prediction. The farmer help chat is a small rule-guided Q&A flow, not a generative AI service.
- Marketplace links are generic Arabian Jasmine condition searches (Amazon India, Flipkart, AgriBegri), not endorsements or treatment recommendations. Check the current product label and consult a local horticulture expert before use. Do not infer pesticide dose from the model.

## Advisory and safety

Advice is informational and conservative. This prototype does not prescribe chemical products or doses. Confirm symptoms with a local agricultural extension officer before treatment, especially for rapidly spreading or regulated diseases. The confidence score is a model score, not calibrated diagnostic certainty.

For a shared or public deployment, configure a strong `SECRET_KEY`, enable HTTPS, review privacy and retention needs, and add authentication and rate limiting. This local student prototype binds to Flask's development server.
