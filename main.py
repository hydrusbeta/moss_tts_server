import argparse
import base64
import json
import os.path
import subprocess
import tempfile
import traceback

import hay_say_common as hsc
import jsonschema
from flask import Flask, request
from hay_say_common.cache import Stage
from jsonschema import ValidationError

ARCHITECTURE_NAME = 'moss_tts'
ARCHITECTURE_ROOT = os.path.join(hsc.ROOT_DIR, ARCHITECTURE_NAME)
TEMP_FILE_EXTENSION = '.wav'
OUTPUT_PREFIX = 'moss_tts_out' # The CLI requires that we specify a filename prefix, not just a directory.

PYTHON_EXECUTABLE = os.path.join(hsc.ROOT_DIR, '.venvs', ARCHITECTURE_NAME, 'bin', 'python')
INFERENCE_CODE_PATH = os.path.join(ARCHITECTURE_ROOT, 'moss_tts_torchopt_runner_bundle', 'run_tts_torchopt.py')

# From https://huggingface.co/OpenMOSS-Team/MOSS-TTS#supported-languages
SUPPORTED_LANGUAGES = ['zh', 'es', 'it', 'ru', 'pl', 'da', 'el', 'en', 'fr', 'hu', 'fa', 'pt', 'sv', 'tr', 'de', 'ja', 'ko', 'ar', 'cs']

app = Flask(__name__)

print(ARCHITECTURE_ROOT)
print(PYTHON_EXECUTABLE)
print(INFERENCE_CODE_PATH)

def register_methods(cache):
    @app.route('/generate', methods=['POST'])
    def generate() -> (str, int):
        code = 200
        message = ""
        try:
            (user_text, character, style_text, language, emotion, emotion_energy, text_temperature, text_top_k,
             text_top_p, audio_temperature, audio_top_p, repetition_penalty, rvq_codebook_layers,
             output_filename_sans_extension, gpu_id, session_id) = parse_inputs()
            with tempfile.TemporaryDirectory() as tempdir:
                execute_program(user_text, character, style_text, language, emotion, emotion_energy, text_temperature,
                                text_top_k, text_top_p, audio_temperature, audio_top_p, repetition_penalty,
                                rvq_codebook_layers, gpu_id, tempdir)
                copy_output(tempdir, output_filename_sans_extension, session_id)
        except BadInputException:
            code = 400
            message = traceback.format_exc()
        except Exception:
            code = 500
            message = ('An error occurred while generating the output: \n' + traceback.format_exc() +
                       '\n\nPayload:\n' + json.dumps(request.json))

        # The message may contain quotes and curly brackets which break JSON syntax, so base64-encode the message.
        message = base64.b64encode(bytes(message, 'utf-8')).decode('utf-8')
        response = {
            "message": message
        }

        return json.dumps(response, sort_keys=True, indent=4), code

    @app.route('/gpu-info', methods=['GET'])
    def get_gpu_info():
        return hsc.get_gpu_info_from_another_venv(PYTHON_EXECUTABLE)

    def get_emotion_index(emotion, character):
        emotions = get_available_traits(character)
        if emotion in emotions:
            return emotions.index(emotion)
        else:
            raise BadInputException(f'emotion {emotion} is not valid for character {character}. Expected one of {emotions}.')

    @app.route('/available-traits/<character>', methods=['GET'])
    def get_available_traits(character):
        traits = []
        character_dir = hsc.character_dir(ARCHITECTURE_NAME, character)
        embedded_styles_path = os.path.join(character_dir, 'embedded_styles.json')
        if os.path.exists(embedded_styles_path):
            with open(embedded_styles_path, 'r') as file:
                traits = json.load(file)
        else:
            # This is not necessarily an error condition. It just means there are no emotions embedded in the model.
            print(f"embedded_styles.json does not exist in {character_dir}", flush=True)
        return traits

    schema = {
        'type': 'object',
        'properties': {
            'Inputs': {
                'type': 'object',
                'properties': {
                    'User Text': {'type': 'string'},
                },
                'required': ['User Text']
            },
            'Options': {
                'type': 'object',
                'properties': {
                    'Character': {'type': 'string'},
                    'Style Text': {'type': 'string'},
                    'Language': {'enum': SUPPORTED_LANGUAGES},
                    'Emotion': {'type': 'string'},
                    'Emotion Energy': {'type': 'number', 'minimum': 0, 'maximum': 1},
                    'Text Temperature': {'type': 'number', 'minimum': .00001, 'maximum': 1},
                    'Text Top-K': {'type': 'integer', 'minimum': 1, 'maximum': 50},
                    'Text Top-P': {'type': 'number', 'minimum': .00001, 'maximum': 1},
                    'Audio Temperature': {'type': 'number', 'minimum': .00001, 'maximum': 1},
                    'Audio Top-P': {'type': 'number', 'minimum': .00001, 'maximum': 1},
                    'Repetition Penalty': {'type': 'number', 'minimum': .00001, 'maximum': 2},
                    'RVQ Codebook Layers': {'type': 'integer', 'minimum': 1, 'maximum': 32},
                },
                'required': ['Character']
            },
            'Output File': {'type': 'string'},
            'GPU ID': {'type': ['string', 'integer']},
            'Session ID': {'type': ['string', 'null']}
        },
        'required': ['Inputs', 'Options', 'Output File', 'GPU ID', 'Session ID']
    }

    def parse_inputs():
        try:
            jsonschema.validate(instance=request.json, schema=schema)
        except ValidationError as e:
            raise BadInputException(e.message)

        user_text = request.json['Inputs']['User Text']
        character = request.json['Options']['Character']
        style_text = request.json['Options'].get('Style Text')
        language = request.json['Options'].get('Language')
        emotion = request.json['Options'].get('Emotion')
        emotion_energy = request.json['Options'].get('Emotion Energy')
        text_temperature = request.json['Options'].get('Text Temperature')
        text_top_k = request.json['Options'].get('Text Top-K')
        text_top_p = request.json['Options'].get('Text Top-P')
        audio_temperature = request.json['Options'].get('Audio Temperature')
        audio_top_p = request.json['Options'].get('Audio Top-P')
        repetition_penalty = request.json['Options'].get('Repetition Penalty')
        rvq_codebook_layers = request.json['Options'].get('RVQ Codebook Layers')
        output_filename_sans_extension = request.json['Output File']
        gpu_id = request.json['GPU ID']
        session_id = request.json['Session ID']

        return (user_text, character, style_text, language, emotion, emotion_energy, text_temperature, text_top_k,
                text_top_p, audio_temperature, audio_top_p, repetition_penalty, rvq_codebook_layers,
                output_filename_sans_extension, gpu_id, session_id)

    class BadInputException(Exception):
        pass

    def get_character_index(character, character_dir):
        characters_json = os.path.join(character_dir, 'embedded_characters.json')
        if not os.path.exists(characters_json):
            return 0 # Assuming this is not a multispeaker model. Hopefully 0 will just work.
        with open(characters_json, 'r') as file:
            characters = json.load(file)
            if character in characters:
                return characters.index(character)
            else:
                raise Exception(f"{character} was not found in the model. Expected one of: {characters}")

    def is_integer(s):
        try:
            int(s)
            return True
        except ValueError:
            return False

    def is_valid_GPU(gpu_id):
        gpus = get_gpu_info()
        if is_integer(gpu_id):
            return 0 <= int(gpu_id) < len(gpus)
        else:
            return gpu_id in [gpu['name'] for gpu in gpus]

    def execute_program(user_text, character, style_text, language, emotion, emotion_energy, text_temperature,
                                text_top_k, text_top_p, audio_temperature, audio_top_p, repetition_penalty,
                                rvq_codebook_layers, gpu_id, tempdir):
        character_dir = hsc.character_dir(ARCHITECTURE_NAME, character)
        use_gpu = is_valid_GPU(gpu_id)
        arguments = [
            # Pass user inputs
            '--text', user_text,
            '--checkpoint', character_dir,
            '--speaker-id', str(get_character_index(character, character_dir)),
            *(['--style-text', style_text] if style_text is not None else [None, None]),
            *(['--language', language] if language is not None else [None, None]),
            *(['--style-emotion-id', str(get_emotion_index(emotion, character_dir))] if emotion is not None else [None, None]),
            *(['--style-energy', str(emotion_energy)] if emotion_energy is not None else [None, None]),
            *(['--text-temperature', str(text_temperature)] if text_temperature is not None else [None, None]),
            *(['--text-top-k', str(text_top_k)] if text_top_k is not None else [None, None]),
            *(['--text-top-p', str(text_top_p)] if text_top_p is not None else [None, None]),
            *(['--audio-temperature', str(audio_temperature)] if audio_temperature is not None else [None, None]),
            *(['--audio-top-p', str(audio_top_p)] if audio_top_p is not None else [None, None]),
            *(['--audio-repetition-penalty', str(repetition_penalty)] if repetition_penalty is not None else [None, None]),
            *(['--n-vq-for-inference', str(rvq_codebook_layers)] if rvq_codebook_layers is not None else [None, None]),
            # Configure output location
            '--output-prefix', os.path.join(tempdir, OUTPUT_PREFIX),
            # Use default values from the gradio demo where they differ from the CLI default values
            '--vocoder-bucket-frames', '64',
            '--triton-top-p',
            '--packed-local-qkv',
            '--packed-local-mlp',
            '--static-packed-weights',
            # Generate only a single output
            '--warmup', '0',
            '--repeat', '1',
            # turn off torch optimization and compilation. These slow things down if you're only doing 1 generation.
            '--torch-opt-mode', 'none',
            '--no-compile-global-transformer',
            # Configure for CPU or GPU. Onnx is currently not supported.
            '--decoder4-features-runtime', 'torch_fp16', # Same for both CPU and GPU on torch. Onnx would use 'onnx'
            *(['--decoder4-features-onnx', '~/hay_say/moss_tts/istftnet2_decoder4_50hz/istftnet2_decoder_cuda.ts'] if use_gpu else ['--decoder4-features-onnx', '~/hay_say/moss_tts/istftnet2_decoder4_50hz/istftnet2_decoder_cpu.ts']), # Onnx would use '~/hay_say/moss_tts/istftnet2_decoder4_50hz/istftnet2_decoder.onnx'
            *(['--decoder-runtime', 'torchscript_cuda'] if use_gpu else ['--decoder-runtime', 'torchscript_cpu']), # Onnx would use 'onnx_cpu'
            *(['--decoder4-provider', 'CUDAExecutionProvider'] if use_gpu else ['--decoder4-provider', 'CPUExecutionProvider']), # I think onnx would use 'CPUExecutionProvider' too. The full set of options are: ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'AzureExecutionProvider', 'CPUExecutionProvider']
        ]
        arguments = [argument for argument in arguments if argument]  # Removes all "None" objects in the list.
        env = hsc.select_hardware(gpu_id)
        subprocess.run([PYTHON_EXECUTABLE, INFERENCE_CODE_PATH, *arguments], env=env)

    def copy_output(tempdir, output_filename_sans_extension, session_id):
        array_output, sr_output = hsc.read_audio(hsc.get_single_file_with_extension(tempdir, '.wav'))
        cache.save_audio_to_cache(Stage.OUTPUT, session_id, output_filename_sans_extension, array_output, sr_output)


def parse_arguments():
    parser = argparse.ArgumentParser(prog='main.py', description='A webservice interface for voice conversion with RVC')
    parser.add_argument('--cache_implementation', default='file', choices=hsc.cache_implementation_map.keys(), help='Selects an implementation for the audio cache, e.g. saving them to files or to a database.')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_arguments()
    cache = hsc.select_cache_implementation(args.cache_implementation)
    register_methods(cache)
    app.run(host='0.0.0.0', port=6581)





