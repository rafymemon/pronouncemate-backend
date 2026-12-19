# PronounceMate AI Backend 🎙️🤖

The backend engine for **PronounceMate**, an AI-powered real-time English pronunciation detection and improvement system designed specifically for language learners. This server handles secure authentication, session state management, and aggregates deep learning analytics for phoneme-level and audio classification pipelines.

---

## 🚀 Key Features Shipped
* **Token-Based Authentication:** Secure user sign-up and login pipelines managed via Django REST Framework (`rest_framework.authtoken`).
* **Granular Analytics Datastore:** Tracks user proficiency levels (`Beginner`, `Intermediate`, `Advanced`), targeted reference accents, evaluation high scores, and persistent history.
* **Relational Pipeline Schema:** Seamless relational persistence mapping individual `PhonemeError` instances (`substitution`, `omission`, `insertion`, `skipped`) directly back to their parent `PracticeSession`.
* **Dynamic Content Engine:** Supports system-shipped standard evaluation materials as well as custom multi-format document text uploading (`python-docx` integrated).

---

## 📁 Repository Structure

The core codebase is organized within an industry-standard full-stack layout:
* **`core/`** - Project configuration root housing global settings (`settings.py`), routing architectures (`urls.py`), and WSGI definitions.
* **`api/`** - The primary MVC application containing evaluation engines, relational endpoint models, and serialization rules.
    * `models.py` - Custom schema rules processing data flows for profiles, script items, practice logs, and error records.
    * `serializers.py` - Data parsers translating complex DB records to mobile-friendly JSON formats.
    * `views.py` / `urls.py` - System endpoint request controllers mapping REST requests safely.

---

## 🛠️ Tech Stack & Dependencies
* **Language/Framework:** Python 3.12, Django 5.x
* **API Wrapper:** Django REST Framework (DRF)
* **Cross-Origin Security:** `django-cors-headers` wired to handle physical mobile emulators and native/web execution.
* **Document Parsing:** `python-docx` & `lxml` for custom file intake.
* **Database Driver:** `psycopg2-binary` supporting connection routing directly to local/cloud PostgreSQL configurations.

---

## ⚙️ Local Installation & Setup

### 1. System Requirements & Clone
Ensure you are running Python 3.12+ on your host environment (Ubuntu 24.04 LTS recommended):
```bash
git clone https://github.com/rafymemon/pronouncemate-backend.git
cd pronouncemate-backend
```

### 2. System packages (required — not installed by pip)
The pronunciation pipeline shells out to **espeak** (via `phonemizer`) and
downloads NLTK data and Hugging Face models on first use:
```bash
sudo apt update && sudo apt install -y espeak-ng postgresql
python -m nltk.downloader cmudict   # or let the server download it on first import (needs internet)
```
Without espeak, every acoustic phoneme reference is empty and words degrade
to the text fallback. Model downloads (Whisper `tiny.en` + `small.en`,
Wav2Vec2 `facebook/wav2vec2-lv-60-espeak-cv-ft`, `g2p_en` data) happen
automatically on first use from Hugging Face — allow internet access and a
few GB of disk in `~/.cache/huggingface`.

### 3. PostgreSQL database
SQLite will **not** work — the settings use PostgreSQL only. Create the
database and role before migrating:
```bash
sudo -u postgres psql -c "CREATE USER pm_user WITH PASSWORD 'your-password';"
sudo -u postgres psql -c "CREATE DATABASE pronouncemate_db OWNER pm_user;"
```

### 4. Environment file
```bash
cp .env.example .env
# Edit .env: set SECRET_KEY, DB_PASSWORD, and (for real OTP emails)
# EMAIL_HOST_USER / EMAIL_HOST_PASSWORD (Gmail app password).
# GEMINI_API_KEY is needed for AI focus/rotation/custom scripts.
```

### 5. Isolate Dependencies
```
python3 -m venv env
source env/bin/activate
```

### 6. Install Package Buffers
```
pip install --default-timeout=1000 -r requirements.txt
```
Note: the full requirements include torch + CUDA wheels (multi-GB). On a
CPU-only machine you can install the server-only subset first
(`Django djangorestframework channels daphne python-dotenv psycopg2-binary
python-docx`) to run `check` / migrations, and add the ML stack separately.

### 7. Database Schema Lifecycle & Migrations

```
python manage.py makemigrations
python manage.py migrate
```

### 8. Seed content & admin user (optional but recommended)
```
python manage.py seed_scripts      # 60 built-in practice scripts
python manage.py createsuperuser   # for /admin/
```

### 9. Launch the server
Use **Daphne**, not `runserver` — the live-practice WebSocket
(`ws/practice/`) only works under ASGI, and `runserver` serves WSGI:
```bash
LOAD_MODELS=1 daphne -b 0.0.0.0 -p 8000 core.asgi:application
```
`LOAD_MODELS=1` preloads Whisper + Wav2Vec2 at startup (otherwise the first
`/api/analyze/` request pays the cold model load). For quick API-only
testing without the ML models, plain `python manage.py runserver` works,
but WebSockets will not connect.

The Flutter app reaches the backend at `http://<your-LAN-IP>:8000`
(or `http://10.0.2.2:8000` from the Android emulator).
