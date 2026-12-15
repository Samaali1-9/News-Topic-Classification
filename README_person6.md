## ELECTRA-small, FastAPI service and Frontend (Person 6)

### Model notebook
`notebooks/05_electra_model.ipynb` fine-tunes `google/electra-small-discriminator` on the shared split
(seed 42, max length 128, batch size 32, 3 epochs; learning rate tuned on the validation set).
It saves the model to `models/electra/` (~55 MB, small enough for a normal GitHub push) and its results to
`docs/results/electra_*.{json,csv,png}`.

### Folder layout the API expects
```
models/
  bert/  roberta/  distilbert/  albert/  electra/  deberta/     # each created with save_pretrained
```
Each folder must contain `config.json`, the weights (`model.safetensors`) and the tokenizer files.
A missing folder is not an error: that model is reported as "not available" and the API still starts.

### Run the API
```bash
pip install -r api/requirements.txt
uvicorn api.app:app --host 0.0.0.0 --port 8000      # from the repository root
```
Open **http://127.0.0.1:8000/docs** (Swagger UI) to test every endpoint. Models are loaded once at startup.
Use `MODELS_DIR=/path/to/models` to load the models from another folder.

| Endpoint | Description |
|---|---|
| `GET /health` | API status, models loaded at startup, models not available |
| `GET /models` | The six compared models and whether each one is available |
| `POST /predict` | `{"text": "...", "model": "electra"}` returns label, confidence, all class probabilities, latency |
| `POST /predict/compare` | Runs the text through every available model |

Example:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"text": "Apple unveils a new chip that makes laptops faster", "model": "electra"}'
```
Errors are explicit: empty/blank text or text over 5000 characters -> `422`; unknown model name -> `422`
(lists the valid names); a valid model whose files are not on the server -> `404` (lists available models).

Tests:
- `pytest api/test_api.py -q` - offline logic tests with a fake model (no GPU / download needed)
- `python api/test_real.py` - real end-to-end test: loads `models/electra/`, starts the server and calls every endpoint

### Run the Frontend (Streamlit)
Start the API first, then in a second terminal:
```bash
pip install -r frontend/requirements.txt
streamlit run frontend/streamlit_app.py
```
Choose a model, type a news text (or click an example), press **Classify** to see the topic, the confidence and
the probability of each class. Tick *Compare all available models* to see every model side by side.
If the API runs elsewhere: `API_URL=http://host:8000 streamlit run frontend/streamlit_app.py`.
