# Build as:
# build --tag hydrusbeta/hay_say:moss_tts_triton_client .

FROM python:3.10.16-bullseye
ENV TZ=Etc/GMT
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone
RUN apt update && apt install -y --no-install-recommends \
    git \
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

# Install the dependencies for the MOSS-TSS interface code.
RUN python -m pip install \
    --timeout=300 \
    --no-cache-dir \
    hay_say_common==1.0.8 \
    jsonschema==4.26.0 \
    tritonclient[http]

## Clone the Hay Say interface code
RUN git clone -b triton_edition --single-branch -q https://github.com/hydrusbeta/moss_tts_server.git ~/hay_say/moss_tts_server
WORKDIR $HOME_DIR/hay_say/moss_tts

# Expose port 6582, the port that Hay Say uses for MOSS-TTS.
EXPOSE 6582

## Execute the Hay Say interface code
CMD ["/bin/sh", "-c", "~/hay_say/.venvs/moss_tts_server/bin/python ~/hay_say/moss_tts_server/main.py --cache_implementation file --max-new-tokens 250"]