# Use Nvidia Cuda container base, sync the timezone to GMT, and install necessary package dependencies. Binaries are
# not available for some python packages, so pip must compile them locally. This is why g++, make, and python3.9-dev are
# included in the list below. Cuda 11.8 is used instead of 12 for backwards compatibility. Cuda 11.8 supports compute
# capability 3.5 through 9.0.
FROM nvidia/cuda:11.8.0-base-ubuntu20.04
ENV TZ=Etc/GMT
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone
RUN apt update && apt install -y --no-install-recommends \
    git \
    gcc \
    g++ \
    python3.9-dev \
    python3.9-venv \
    wget

# Switch to a limited user
ARG LIMITED_USER=luna
RUN useradd --create-home --shell /bin/bash $LIMITED_USER
USER $LIMITED_USER

# Some Docker directives (such as COPY and WORKDIR) and linux command options (such as wget's directory-prefix option)
# do not expand the tilde (~) character to /home/<user>, so define a temporary variable to use instead.
ARG HOME_DIR=/home/$LIMITED_USER

# Download the pretrained audio tokenizer models.
RUN mkdir -p ~/hay_say/temp_downloads/moss_audio_tokenizer/ && \
    wget https://huggingface.co/ZDisket/MOSS-TTS-PNY/resolve/main/moss_audio_tokenizer/model-00001-of-00002.safetensors --directory-prefix=$HOME_DIR/hay_say/temp_downloads/moss_audio_tokenizer/ && \
    wget https://huggingface.co/ZDisket/MOSS-TTS-PNY/resolve/main/moss_audio_tokenizer/model-00002-of-00002.safetensors --directory-prefix=$HOME_DIR/hay_say/temp_downloads/moss_audio_tokenizer/

# Create virtual environments for MOSS-TTS and Hay Say's moss_tts_server.
RUN python3.9 -m venv ~/hay_say/.venvs/moss_tts; \
    python3.9 -m venv ~/hay_say/.venvs/moss_tts_server

# Install all python dependencies for MOSS-TTS that are needed for inference.
# Note: This is done *before* cloning the repository because the dependencies are likely to change less often than the
# MOSS-TTS code itself. Cloning the repo after installing the requirements helps the Docker cache optimize build time.
# See https://docs.docker.com/build/cache
RUN ~/hay_say/.venvs/moss_tts/bin/pip install \
    --timeout=300 \
    --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cu118 \
    gradio==4.44.1 \
    numpy==2.0.2 \
    onnxruntime-gpu==1.16.3 \
    safetensors==0.7.0 \
    torch==2.6.0+cu118 \
    torchaudio==2.6.0+cu118 \
    transformers==4.57.6 \
    triton==3.2.0

# Install the dependencies for the MOSS-TSS interface code.
RUN ~/hay_say/.venvs/moss_tts_server/bin/pip install --timeout=300 --no-cache-dir \
    hay_say_common==1.0.8 \
    jsonschema==4.25.1 \
    safetensors==0.7.0

# Clone ZDisket's modified version of MOSS-TTS and checkout a specific commit that is known to work with this docker
# file and with Hay Say.
RUN git clone -b main --single-branch -q https://huggingface.co/ZDisket/MOSS-TTS-PNY ~/hay_say/moss_tts
WORKDIR $HOME_DIR/hay_say/moss_tts
RUN git reset --hard 74ac54a5ab89d1803b68a0a83450eb4682603f1d # Jun 30, 2026

## Clone the Hay Say interface code
RUN git clone -b main --single-branch -q https://github.com/hydrusbeta/moss_tts_server.git ~/hay_say/moss_tts_server

# Move the pretrained models to the expected directories.
RUN mv ~/hay_say/temp_downloads/moss_audio_tokenizer/* ~/hay_say/moss_tts/moss_audio_tokenizer

# Expose port 6582, the port that Hay Say uses for MOSS-TTS.
# Also expose port 7860, in case someone wants to use the default port of the gradio UI.
EXPOSE 6582
EXPOSE 7860

## Execute the Hay Say interface code
CMD ["/bin/sh", "-c", "~/hay_say/.venvs/moss_tts_server/bin/python ~/hay_say/moss_tts_server/main.py --cache_implementation file"]