# ENM-MCL (ICRA 2025): localization experiment with the released map model.
#
#   docker build -t enm-mcl .
#   mkdir -p data results
#   docker run --rm --init --gpus all --user "$(id -u):$(id -g)" \
#     -v "$PWD/data:/opt/enm-mcl/data" -v "$PWD/results:/opt/enm-mcl/results" enm-mcl
#
# The first run downloads 350 MB (test data and map model) from the authors' server.
# It needs an NVIDIA GPU with about 5 GB of free memory (CPU only: see docker/suggested_fixes.patch).
# It prints the values of Table I and "[demo] RESULT: PASS" or "FAIL".
# One run only:  ... enm-mcl bash docker/run_demo.sh probe <sequence 1-5> <seed> <tag>
# The authors' files are not changed in the image. Map training (run_mapping.py) is not part of this image's demo.
FROM python:3.10-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends cmake g++ make libeigen3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/enm-mcl
COPY environment.yml ./
COPY docker/constraints.py docker/
# Versions come from the upstream environment.yml; only the packages that the code imports.
RUN pip install --no-cache-dir pip==25.0.1 setuptools==75.8.2 wheel==0.45.1 pyyaml==6.0.2 "pybind11[global]==2.13.6" \
    && python docker/constraints.py environment.yml > /opt/constraints.txt \
    && pip install --no-cache-dir -c /opt/constraints.txt \
       --extra-index-url https://download.pytorch.org/whl/cu118 \
       torch numpy scipy matplotlib evo tqdm requests

COPY . .
RUN cd localization/mcl \
    && CMAKE_BUILD_PARALLEL_LEVEL=2 CMAKE_ARGS="-DPython_EXECUTABLE=/usr/local/bin/python3" make \
    && mkdir -p /opt/enm-mcl/data /opt/enm-mcl/results

ENV MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl HOME=/tmp PYTHONUNBUFFERED=1
RUN useradd --create-home demo && chown demo /opt/enm-mcl/data /opt/enm-mcl/results
USER demo
CMD ["bash", "docker/run_demo.sh"]
