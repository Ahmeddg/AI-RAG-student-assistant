FROM python:3.11-slim
WORKDIR /app

# Install system packages and Node.js (for Inngest CLI)
RUN apt-get update \
	&& apt-get install -y build-essential libpq-dev curl ca-certificates gnupg2 \
	&& curl -fsSL https://deb.nodesource.com/setup_18.x | bash - \
	&& apt-get install -y nodejs \
	&& rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt




# Copy app source
COPY . /app
EXPOSE 8000
CMD ["uvicorn", "fastapi_app:app", "--host", "0.0.0.0", "--port", "8000"]
