# quantlab sandbox image: a pinned slim Python, numpy, the thin client, and nothing else.
#
# Build (needs network once, to pull the base image and the numpy wheel):
#   uv run python -m quantlab.sandbox.runner build
# which runs, from src/quantlab/sandbox/:
#   docker build -f image/Dockerfile --build-arg NUMPY_VERSION=<host numpy> -t quantlab-sandbox:1 .
#
# NUMPY_VERSION is set to the host's numpy so both isolation levels compute the same bits.
# After the first pull, replace the tag below with the image digest (python@sha256:...) to
# pin the base exactly; the digest could not be looked up when this file was written.
ARG PYTHON_VERSION=3.13.12
FROM python:${PYTHON_VERSION}-slim

ARG NUMPY_VERSION
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install --only-binary=:all: "numpy==${NUMPY_VERSION}" \
    && pip uninstall -y pip setuptools wheel 2>/dev/null || true
COPY child_client.py /opt/quantlab/quantlab_sandbox.py
RUN chmod 0444 /opt/quantlab/quantlab_sandbox.py && mkdir /scratch && chmod 0777 /scratch

USER 65534:65534
WORKDIR /scratch
# -P: no script directory on sys.path; -s: no user site; -B: no bytecode files.
# The runner adds: --network none --read-only --tmpfs /scratch --cap-drop ALL and limits.
ENTRYPOINT ["python", "-P", "-s", "-B", "/opt/quantlab/quantlab_sandbox.py"]
