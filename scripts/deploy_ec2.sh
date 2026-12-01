
#!/usr/bin/env bash

set -Eeuo pipefail

APP_DIR="/home/ubuntu/AeroMind-AI"
CONTAINER="aeromind-ai"
CANDIDATE="aeromind-ai-candidate"
BACKUP="aeromind-ai-backup"
IMAGE="aeromind-ai:latest"
HEALTH_URL="http://127.0.0.1:8000/api/health"
TEST_URL="http://127.0.0.1:18000/api/health"

cd "$APP_DIR"

echo "Starting AeroMind AI deployment..."

# 1. Check required files
if [[ ! -f ".env" ]]; then
    echo "ERROR: .env file not found."
    exit 1
fi

# 2. Update source code
git fetch origin main
git reset --hard origin/main

# 3. Build the new Docker image
docker build -t "$IMAGE" .

# 4. Remove any old candidate container
docker rm -f "$CANDIDATE" 2>/dev/null || true

# 5. Start candidate on a temporary port
docker run -d \
    --name "$CANDIDATE" \
    --restart unless-stopped \
    --env-file .env \
    -p 127.0.0.1:18000:8000 \
    "$IMAGE"

# 6. Test candidate health
echo "Testing new application..."

HEALTHY=false

for i in {1..30}; do
    if curl -fsS "$TEST_URL" >/dev/null; then
        HEALTHY=true
        break
    fi
    sleep 5
done

if [[ "$HEALTHY" != "true" ]]; then
    echo "ERROR: Candidate health check failed."
    docker logs --tail 50 "$CANDIDATE" || true
    docker rm -f "$CANDIDATE" || true
    exit 1
fi

# 7. Stop and preserve the current container
docker rm -f "$BACKUP" 2>/dev/null || true
docker stop "$CONTAINER"
docker rename "$CONTAINER" "$BACKUP"

# 8. Start the new application
if ! docker run -d \
    --name "$CONTAINER" \
    --restart unless-stopped \
    --env-file .env \
    -p 8000:8000 \
    "$IMAGE"; then

    echo "ERROR: New container failed. Restoring previous container."
    docker rm -f "$CONTAINER" 2>/dev/null || true
    docker rename "$BACKUP" "$CONTAINER"
    docker start "$CONTAINER"
    docker rm -f "$CANDIDATE" || true
    exit 1
fi

# 9. Remove temporary candidate
docker rm -f "$CANDIDATE" || true

# 10. Verify production health
HEALTHY=false

for i in {1..30}; do
    if curl -fsS "$HEALTH_URL" >/dev/null; then
        HEALTHY=true
        break
    fi
    sleep 5
done

if [[ "$HEALTHY" != "true" ]]; then
    echo "ERROR: Production health check failed. Rolling back."

    docker rm -f "$CONTAINER" 2>/dev/null || true
    docker rename "$BACKUP" "$CONTAINER"
    docker start "$CONTAINER"
    exit 1
fi

# 11. Remove previous container after successful deployment
docker rm -f "$BACKUP"

echo "=================================="
echo "AeroMind AI deployment successful!"
echo "Health check: HTTP 200"
echo "=================================="
