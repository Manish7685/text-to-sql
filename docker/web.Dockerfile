# SQL-5 step 4: React UI image (static files served by unprivileged nginx on port 8080).
# Build from the repository root, because the Metrics page imports results/sql3 and results/sql4
# at build time:
#   docker build -f docker/web.Dockerfile -t text2sql-web .
# VITE_API_BASE_URL is baked into the bundle at build time (the browser calls the API directly).
# It is not a secret; the UI needs none.

ARG NODE_IMAGE=node:24.23.0-alpine3.25@sha256:c20202e30389495313c0525dea9595a486ff2b09dda6bdf40bf95706e2498a54
ARG NGINX_IMAGE=nginxinc/nginx-unprivileged:1.30.6-alpine3.24@sha256:f5116ed4606f3eb015dd4a8e28cb9b351476dc0ad4bc6e9f93b19cec130cdf03

# --------------------------------------------------------------------------------------- build
FROM ${NODE_IMAGE} AS build
WORKDIR /repo/web

# Dependencies exactly as locked (package-lock.json integrity hashes).
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund

# Source, then the two committed result files the Metrics page imports as ../../../results/...
COPY web/ ./
COPY results/sql3/comparison.json /repo/results/sql3/comparison.json
COPY results/sql4/comparison.json /repo/results/sql4/comparison.json

ARG VITE_API_BASE_URL=http://localhost:8000
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}
RUN npm run build

# ------------------------------------------------------------------------------------- runtime
FROM ${NGINX_IMAGE} AS runtime
# The image runs as the unprivileged nginx user and listens on 8080 by default.
COPY --from=build /repo/web/dist /usr/share/nginx/html
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["wget", "-q", "-O", "/dev/null", "http://127.0.0.1:8080/"]
