.PHONY: install api dashboard test eval sample smoke

install:
	python -m pip install -r requirements.txt

api:
	uvicorn app.main:app --reload --port 8000

dashboard:
	streamlit run dashboard/streamlit_app.py

test:
	python -m pytest tests/ -q

eval:
	python -m eval.run_eval --manifest samples/eval_manifest.example.json --out results

sample:
	python scripts/make_sample_call.py --out samples/sample_call_egyptian.wav
