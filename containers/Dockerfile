ARG BUILD_BASE_IMAGE="pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel@sha256:53ab3de62f6101d1e42f9be28623ab7a468a24c070d632f211ed576e30b6abd3"
ARG RUNTIME_BASE_IMAGE="pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be"

FROM ${BUILD_BASE_IMAGE} AS deps

ARG AWSCLI_VERSION="2.22.0"
ARG AWSCLI_SHA256_AMD64="f315aa564190a12ae05a05bd8ab7b0645dd4a1ad71ce9e47dae4ff3dfeee8ceb"
ARG AWSCLI_SHA256_ARM64="c932ac00901ea3c430f3829140b8dc00fa6e9b8b99d6891929a4795947de7f3e"
ARG TARGETARCH

ENV PIP_ROOT_USER_ACTION=ignore \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        ninja-build \
        python3.12-venv \
        unzip \
    && rm -rf /var/lib/apt/lists/*

RUN case "${TARGETARCH}" in \
        amd64) aws_arch=x86_64; aws_archive_sha256="${AWSCLI_SHA256_AMD64}" ;; \
        arm64) aws_arch=aarch64; aws_archive_sha256="${AWSCLI_SHA256_ARM64}" ;; \
        *) echo "Unsupported AWS CLI architecture: ${TARGETARCH}" >&2; exit 1 ;; \
    esac \
    && curl --fail --silent --show-error --location \
        "https://awscli.amazonaws.com/awscli-exe-linux-${aws_arch}-${AWSCLI_VERSION}.zip" \
        --output /tmp/awscliv2.zip \
    && echo "${aws_archive_sha256}  /tmp/awscliv2.zip" | sha256sum --check --status \
    && unzip -q /tmp/awscliv2.zip -d /tmp \
    && /tmp/aws/install --bin-dir /usr/local/bin --install-dir /usr/local/aws-cli \
    && rm -rf /tmp/aws /tmp/awscliv2.zip \
    && aws --version

COPY containers/pylock.toml /tmp/pylock.toml
RUN pybin="$(command -v python3 || command -v python)" \
    && "$pybin" -m venv --system-site-packages /opt/venv \
    && /opt/venv/bin/python -m pip install --no-cache-dir pip==26.1.2 \
    && /opt/venv/bin/python -m pip install --no-cache-dir -r /tmp/pylock.toml \
    && /opt/venv/bin/python -c "import tensorrt as trt; from cuda.bindings import runtime; print('TensorRT:', trt.__version__)" \
    && /opt/venv/bin/python -m pip check \
    && rm /tmp/pylock.toml

FROM ${RUNTIME_BASE_IMAGE} AS runtime

ARG APP_UID=1000
ARG APP_GID=1000

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=deps /opt/venv /opt/venv
COPY --from=deps /usr/local/aws-cli /usr/local/aws-cli
RUN ln -s /usr/local/aws-cli/v2/current/bin/aws /usr/local/bin/aws

RUN if getent group app >/dev/null; then \
        :; \
    elif getent group "${APP_GID}" >/dev/null; then \
        groupadd app; \
    else \
        groupadd --gid "${APP_GID}" app; \
    fi \
    && if id -u app >/dev/null 2>&1; then \
        :; \
    elif getent passwd "${APP_UID}" >/dev/null; then \
        useradd --gid app --create-home --shell /bin/bash app; \
    else \
        useradd --uid "${APP_UID}" --gid app --create-home --shell /bin/bash app; \
    fi

WORKDIR /app
USER app

USER root
RUN mkdir -p /app/local_cache /app/logs /app/test_out /app/temp_data \
    && chown "${APP_UID}:${APP_GID}" /app/local_cache /app/logs /app/test_out /app/temp_data

COPY --chown=${APP_UID}:${APP_GID} extractor_engine /app/extractor_engine
COPY --chown=${APP_UID}:${APP_GID} extractors /app/extractors
COPY --chown=${APP_UID}:${APP_GID} runs/eff_rb_job_01.yaml /app/eff_rb_job_01.yaml
COPY --chown=${APP_UID}:${APP_GID} runs/eff_rb_lm_job_01.yaml /app/eff_rb_lm_job_01.yaml
COPY --chown=${APP_UID}:${APP_GID} runs/run_eff_extractor_aws.py /app/run_eff_extractor_aws.py

USER ${APP_UID}:${APP_GID}

CMD ["python", "run_eff_extractor_aws.py"]
