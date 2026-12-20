# BrainScan inference service

This FastAPI application loads the model selected by `MODEL_PATH`, uses the supplied class/preprocessing configs, fetches a short-lived private Cloudinary image, and returns prediction probabilities. Grad-CAM is returned only when a compatible model-specific configuration is available.

## Setup

Python 3.10–3.12 is recommended. From `ai-service`:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

Generate a long random key, for example with `openssl rand -hex 32`, and put the same value in `AI_SERVICE_API_KEY` in both `ai-service/.env` and `server/.env`. Keep both env files private and untracked.

Start from `ai-service` with:

```sh
set -a
source .env
set +a
uvicorn main:app --host 0.0.0.0 --port 8000
```

The service validates model input/output shape, class count, and Grad-CAM target shape at startup. `/health` reports whether the model loaded. `POST /analyze` requires `Authorization: Bearer <AI_SERVICE_API_KEY>` and the gateway JSON contract described in `../server/AI_SERVICE_CONTRACT.md`.

Set `AI_SERVICE_URL=http://localhost:8000/analyze` in `server/.env`. The Express host must be able to reach the FastAPI host. For deployment, use private networking and HTTPS where applicable; do not expose this service publicly without access controls.

## Important notes

- The model is not downloaded by this service; keep the `.keras` file at the configured path. For the ResNet50 checkpoint, set `MODEL_PATH=models/ResNet50_Fine_Tuned.keras` (or the exact filename you have).
- The ResNet50 notebook preprocesses resized 224×224 RGB pixels with `tf.keras.applications.resnet50.preprocess_input` (Caffe mode), not 1/255 scaling. The service selects `config/resnet50_preprocessing_config.json` automatically when `MODEL_PATH` contains `resnet`; remove any old `PREPROCESSING_PATH` or `CLASS_NAMES_PATH` overrides from `.env` to use the matching ResNet configs. The class order is `glioma`, `meningioma`, `notumor`, `pituitary`.
- The checked-in Grad-CAM target is DenseNet121-specific. ResNet selects `gradcam/resnet50_gradcam_config.json`, which targets the nested `resnet50` backbone's `conv5_block3_out` feature map. Remove any old DenseNet-specific `GRADCAM_CONFIG_PATH` override from `.env` to use this default.
- The supplied ResNet notebook reports 87.19% accuracy on Dataset A's official 1,600-image test set. This is a reported experiment result, not an independently verified measure of the delivered checkpoint; this prototype is not clinically validated and must not be used for diagnosis or treatment decisions.
- Input images are kept in memory and not saved by this app. The service only fetches HTTPS URLs from `api.cloudinary.com` or `res.cloudinary.com`.
- Use de-identified development images only. This academic prototype does not provide clinically validated diagnosis.
