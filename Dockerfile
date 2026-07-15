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
    libsndfile1 \
    python3.9-dev \
    python3.9-venv \
    vim \
    wget

# Switch to a limited user
ARG LIMITED_USER=luna
RUN useradd --create-home --shell /bin/bash $LIMITED_USER
USER $LIMITED_USER

# Some Docker directives (such as COPY and WORKDIR) and linux command options (such as wget's directory-prefix option)
# do not expand the tilde (~) character to /home/<user>, so define a temporary variable to use instead.
ARG HOME_DIR=/home/$LIMITED_USER

# Download the pretrained emotion classifier
RUN mkdir -p ~/hay_say/temp_downloads/moss_tts_local_clipper_checkpoint/ && \
    wget https://huggingface.co/ZDisket/MOSS-TTS-PNY/resolve/main/moss_tts_local_clipper_checkpoint/tokenizer.json --directory-prefix=$HOME_DIR/hay_say/temp_downloads/moss_tts_local_clipper_checkpoint/

# Download the pretrained audio tokenizer models.
RUN mkdir -p ~/hay_say/temp_downloads/moss_audio_tokenizer/ && \
    wget https://huggingface.co/ZDisket/MOSS-TTS-PNY/resolve/main/moss_audio_tokenizer/model-00001-of-00002.safetensors --directory-prefix=$HOME_DIR/hay_say/temp_downloads/moss_audio_tokenizer/ && \
    wget https://huggingface.co/ZDisket/MOSS-TTS-PNY/resolve/main/moss_audio_tokenizer/model-00002-of-00002.safetensors --directory-prefix=$HOME_DIR/hay_say/temp_downloads/moss_audio_tokenizer/

# Download the pretrained Inverse Short-Time Fourier Transform vocoder
RUN mkdir -p ~/hay_say/temp_downloads/istftnet2_decoder4_50hz/ && \
    wget https://huggingface.co/ZDisket/MOSS-TTS-PNY/resolve/main/istftnet2_decoder4_50hz/istftnet2_decoder.onnx --directory-prefix=$HOME_DIR/hay_say/temp_downloads/istftnet2_decoder4_50hz/ && \
    wget https://huggingface.co/ZDisket/MOSS-TTS-PNY/resolve/main/istftnet2_decoder4_50hz/istftnet2_decoder_cpu.ts --directory-prefix=$HOME_DIR/hay_say/temp_downloads/istftnet2_decoder4_50hz/ && \
    wget https://huggingface.co/ZDisket/MOSS-TTS-PNY/resolve/main/istftnet2_decoder4_50hz/istftnet2_decoder_cuda.ts --directory-prefix=$HOME_DIR/hay_say/temp_downloads/istftnet2_decoder4_50hz/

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
    huggingface-hub==0.36.2 \
    numpy==1.26.4 \
    onnxruntime-gpu==1.16.3 \
    safetensors==0.7.0 \
    torch==2.6.0+cu118 \
    torchaudio==2.6.0+cu118 \
    transformers==4.57.6 \
    triton==3.2.0

# This Dockerfile was originally developed using the following constraints after some trial and error:
#    gradio
#    huggingface-hub<1.0
#    numpy<2
#    onnxruntime-gpu
#    safetensors
#    torch==2.6.0+cu118
#    torchaudio==2.6.0+cu118
#    transformers
#    triton
# And then pip-freeze was used to pin the dependencies.
# The transformers module requires huggingface-hub<1.0 (https://huggingface.co/blog/huggingface-hub-v1)
# The onnxruntime module also apparently requires numpy<2

# Install the dependencies for the MOSS-TSS interface code.
RUN ~/hay_say/.venvs/moss_tts_server/bin/pip install --timeout=300 --no-cache-dir \
    hay_say_common==1.0.8 \
    jsonschema==4.25.1

# Clone ZDisket's modified version of MOSS-TTS and checkout a specific commit that is known to work with this docker
# file and with Hay Say.
RUN git clone -b main --single-branch -q https://huggingface.co/ZDisket/MOSS-TTS-PNY ~/hay_say/moss_tts
WORKDIR $HOME_DIR/hay_say/moss_tts
RUN git reset --hard 74ac54a5ab89d1803b68a0a83450eb4682603f1d # Jun 30, 2026

# Edit a couple of files to remove a python feature that is not supported in python 3.9
RUN sed -i 's\| None\\'  ~/hay_say/moss_tts/moss_audio_tokenizer/configuration_moss_audio_tokenizer.py && \
    sed -i 's\| None\\'  ~/hay_say/moss_tts/moss_audio_tokenizer/modeling_moss_audio_tokenizer.py

# Remove a couple of lines that prevent the CPU torch_fp16 vocoder from loading
RUN sed -i '177,178d'  ~/hay_say/moss_tts/moss_tts_torchopt_runner_bundle/portable_tts_runtime.py

# Edit files as needed to enable Audio Top-k filtering
RUN sed -i '149i\ \ \ \ parser.add_argument("--audio-top-k", type=int, default=0)' ~/hay_say/moss_tts/moss_tts_torchopt_runner_bundle/run_tts_torchopt.py && \
    sed -i 's\audio_top_k=None,\audio_top_k=args.audio_top_k,\' ~/hay_say/moss_tts/moss_tts_torchopt_runner_bundle/run_tts_torchopt.py && \
    sed -i 's\audio_top_k=None,\audio_top_k=audio_top_k,\' ~/hay_say/moss_tts/moss_tts_torchopt_runner_bundle/portable_tts_runtime.py && \
    sed -i 's\if layer_config.get("top_k") is not None:\if layer_config.get("top_k") is not None and layer_config.get("top_k") != 0:\' ~/hay_say/moss_tts/moss_tts_local_clipper_checkpoint/modeling_moss_tts.py

## Clone the Hay Say interface code
RUN git clone -b main --single-branch -q https://github.com/hydrusbeta/moss_tts_server.git ~/hay_say/moss_tts_server

# Delete LFS pointers and move the pretrained models to the expected directories.
RUN rm ~/hay_say/moss_tts/moss_tts_local_clipper_checkpoint/tokenizer.json && \
    rm ~/hay_say/moss_tts/istftnet2_decoder4_50hz/istftnet2_* &&\
    mv ~/hay_say/temp_downloads/istftnet2_decoder4_50hz/* ~/hay_say/moss_tts/istftnet2_decoder4_50hz && \
    mv ~/hay_say/temp_downloads/moss_tts_local_clipper_checkpoint/* ~/hay_say/moss_tts/moss_tts_local_clipper_checkpoint && \
    mv ~/hay_say/temp_downloads/moss_audio_tokenizer/* ~/hay_say/moss_tts/moss_audio_tokenizer

# Delete the multispeaker model (this will be downloaded through hay_say_ui and saved to a Docker volume instead)
RUN rm -r ~/hay_say/moss_tts/moss_tts_local_clipper_checkpoint

# Expose port 6582, the port that Hay Say uses for MOSS-TTS.
# Also expose port 7860, in case someone wants to use the default port of the gradio UI.
EXPOSE 6582
EXPOSE 7860

## Execute the Hay Say interface code
CMD ["/bin/sh", "-c", "~/hay_say/.venvs/moss_tts_server/bin/python ~/hay_say/moss_tts_server/main.py --cache_implementation file"]