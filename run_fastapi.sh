#!/bin/bash -i
conda activate llm-rag-dev
# cd src
uvicorn src.api.main:app --host 0.0.0.0 --port 8000