# Early Lung Cancer Detection System

Django web app that classifies a lung CT scan image as benign, malignant or normal using an ensemble of three Keras models (ResNet50, DenseNet121 and a custom CNN). Each analysis gets a report ID that can be searched and printed later. The models were trained on the IQ-OTH/NCCD lung cancer dataset (see `about dataset.txt`) in `Early_Lung_Canser_for_hoting.ipynb`.

For research and education only. It is not a medical diagnosis tool.

Live: https://lungcancer.regmicode.com

## Requirements

- Python 3.11 or 3.12 (the server runs 3.11, and `tensorflow==2.19.0` does not support 3.13)
- About 1.5 GB of disk for the virtual environment (mostly TensorFlow)
- No database server: the app uses SQLite

## Local setup

1. Clone and enter the repo:
   ```bash
   git clone https://github.com/Prasiddha9999/Early_Cancer_Prediction_System.git
   cd Early_Cancer_Prediction_System
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
3. Create your `.env` and fill it in. Set `DJANGO_DEBUG=1` for local development.
   ```bash
   cp .env.example .env
   ```
4. Add the model files. They are large and not in git (`*.keras` is ignored). `prediction/ml_utils.py` loads them from the repo root:
   ```
   best_ResNet50.keras
   best_DenseNet121.keras
   best_EnhancedCNN.keras
   ```
   Copy them from the server, or run the notebook: it trains in Google Colab and saves these files to `/content/drive/MyDrive/Dataset/` in Google Drive. Without them the pages load but analysis fails.
5. Allow local hosts. `ALLOWED_HOSTS` in `lung_cancer_detection/settings.py` lists only the production domains, so Django answers `400 Bad Request` on `127.0.0.1`. Add `'127.0.0.1', 'localhost'` to that list on your machine and do not commit the change.
6. Create the database and an admin user:
   ```bash
   python manage.py migrate
   python manage.py createsuperuser
   ```
7. Run the server:
   ```bash
   python manage.py runserver
   ```
   Open http://127.0.0.1:8000 and the admin at http://127.0.0.1:8000/admin/.

## Environment variables

| Name | Required | Purpose |
|---|---|---|
| `DJANGO_SECRET_KEY` | Required | Django secret key. Startup fails without it. |
| `DJANGO_DEBUG` | Optional | `1` turns on debug mode. Any other value, or unset, means off. |

## Deploy

Open a PR into `main`. To release, merge `main` → `production` with a merge commit. GitHub Actions deploys to the cPanel server automatically. Secrets live only in the server's `.env` and are never committed. The model files are not deployed by Actions. They stay on the server.

## Contributing

Fork the repo, create a branch, and open a PR into `main`. Only the owner merges.
