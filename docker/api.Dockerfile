# SQL-5 step 4: FastAPI + llama.cpp (CPU) API image. Build from the repository root:
#   docker build -f docker/api.Dockerfile -t text2sql-api .
# Model files are never baked in: mount the artifact root (GGUF files, tokenizer, benchmark runs)
# at /artifacts and the Spider databases at /app/data/raw/spider_data, both read-only.
# The API keeps its own checks: the GGUF SHA-256 must match sql5/gguf/manifest.json and the free-RAM
# gate refuses to load a model below its threshold (configs/sql5_gguf.yaml).
#
# CPU target: x86_64 with AVX2/FMA/F16C (x86-64-v3; Intel Haswell 2013+, AMD Zen+). llama.cpp is
# built for that fixed baseline, never with -march=native, so the image does not depend on the CPU of
# the machine that builds it. ARM hosts are not supported by this image.

ARG PYTHON_IMAGE=python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d

FROM ${UV_IMAGE} AS uv

# ------------------------------------------------------------------------------------- builder
FROM ${PYTHON_IMAGE} AS builder

# Compilers and build tools for llama.cpp. They exist only in this stage.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.12 \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src

# 1. Core dependencies exactly as locked (uv verifies the lockfile hashes). Not the project itself:
#    the image runs the package from /app/src, and no dev or sql5-cpu group is installed.
COPY pyproject.toml uv.lock README.md LICENSE THIRD_PARTY_NOTICES.md ./
RUN uv sync --locked --no-dev --no-install-project

# 2. Build tools for the llama-cpp-python source release, hash-pinned, in a separate environment
#    that is not copied into the runtime image (released before the 2026-11-23 supply-chain cutoff).
RUN <<'EOF' cat > /tmp/requirements-build.txt
scikit-build-core==1.1.2 \
    --hash=sha256:7893709119c5ab1be75cd10442383132c9433b9f104dacef5185949efbea7974 \
    --hash=sha256:7f4f959a467692db50bdd1ea7ce1507f2c7972e6023b753ee302d169bc4cec85
packaging==26.3 \
    --hash=sha256:94edc256424af38762eb31306eed28beb9f0efc50a8837492c9d6fd6004aed79 \
    --hash=sha256:d7193f7c8e4e93f444fde0262bf90af30e16fa0ad0ad44cb553c87339b23cd1c
pathspec==1.1.1 \
    --hash=sha256:17db5ecd524104a120e173814c90367a96a98d07c45b2e10c2f3919fff91bf5a \
    --hash=sha256:a00ce642f577bf7f473932318056212bc4f8bfdf53128c78bbd5af0b9b20b189
EOF
RUN python -m venv /opt/build \
    && uv pip install --python /opt/build/bin/python --require-hashes --no-deps \
        -r /tmp/requirements-build.txt

# 3. Split docker/requirements-api.txt: the llama-cpp-python block (source release + hash) is
#    compiled here, everything else is installed as hash-checked wheels.
COPY docker/requirements-api.txt /tmp/requirements-api.txt
RUN awk '/^[a-z]/{p=/^llama-cpp-python==/} p' /tmp/requirements-api.txt > /tmp/req-llama.txt \
    && awk '/^[a-z]/{p=/^llama-cpp-python==/} !p' /tmp/requirements-api.txt > /tmp/req-rest.txt \
    && grep -q '^llama-cpp-python==0.3.36' /tmp/req-llama.txt \
    && ! grep -q '^llama-cpp-python' /tmp/req-rest.txt

# The official PyPI source release of llama-cpp-python 0.3.36. Docker checks the SHA-256 (the same
# hash as in requirements-api.txt) and caches the verified file, so a slow or interrupted download is
# rejected and never repeated once complete.
ADD --checksum=sha256:832db0699007f1be95a7e41ef12e88926b02ba836461e36a36372db2760c1a2e \
    https://files.pythonhosted.org/packages/ec/e9/e7de2b0463ea3ffbf0ede6cb21b58c1258a8f6521aae45ca773a59fe7cf3/llama_cpp_python-0.3.36.tar.gz \
    /tmp/sdist/llama_cpp_python-0.3.36.tar.gz

# 4. Compile llama-cpp-python 0.3.36 for a fixed x86-64-v3 CPU baseline (no -march=native).
#    pip builds from the local file above (no index access) and still checks it against the hash in
#    requirements-api.txt; the build uses only the tools from step 2.
ARG BUILD_JOBS=4
ENV CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_BMI2=ON \
-DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF \
-DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF -DGGML_BLAS=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF \
-DLLAMA_CURL=OFF" \
    CMAKE_BUILD_PARALLEL_LEVEL=${BUILD_JOBS}
RUN /opt/build/bin/python -m pip wheel --no-cache-dir --no-deps --no-build-isolation \
        --no-index --find-links /tmp/sdist \
        --require-hashes -r /tmp/req-llama.txt -w /wheels \
    && ls /wheels/llama_cpp_python-0.3.36-*.whl

# 5. Install the remaining API dependencies (hash-checked), then the wheel built in step 4, and
#    check that every installed package has its dependencies.
RUN uv pip install --python /opt/venv/bin/python --require-hashes --no-deps -r /tmp/req-rest.txt \
    && uv pip install --python /opt/venv/bin/python --no-deps /wheels/llama_cpp_python-0.3.36-*.whl \
    && uv pip check --python /opt/venv/bin/python

# ------------------------------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE} AS runtime

# OpenMP runtime for llama.cpp's CPU threads (the only system library the compiled wheel adds).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --user-group --no-create-home --shell /usr/sbin/nologin app

# Only the finished environment is copied: no compilers, cmake, scikit-build-core or uv.
COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
# Application code and the files the API reads at startup (owned by root, read-only for `app`).
COPY src/text2sql/ src/text2sql/
COPY configs/sql5_api.yaml configs/sql5_gguf.yaml configs/
COPY data/manifest.json data/manifest.json
COPY LICENSE THIRD_PARTY_NOTICES.md ./
RUN python -m compileall -q src/text2sql

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    HF_HOME=/tmp/hf \
    T2S_ARTIFACT_ROOT=/artifacts

USER app
EXPOSE 8000

# Liveness only (/v1/health answers without a model); /v1/ready reports whether a model can serve.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/health', timeout=4)"]

CMD ["python", "-m", "text2sql.api", "--host", "0.0.0.0", "--port", "8000"]
