# SRE RL Environment – Docker image
# Builds on the openenv-base image as required by the framework.
FROM ghcr.io/meta-pytorch/openenv-base:latest

WORKDIR /app

# Install Python dependencies
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy environment source
COPY models.py        ./models.py
COPY client.py        ./client.py
COPY inference.py     ./inference.py
COPY server/          ./server/

# Expose port expected by Hugging Face Spaces and OpenEnv CLI
EXPOSE 7860

# Start the FastAPI server
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]
