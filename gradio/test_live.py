from contextlib import contextmanager
import logging
import os
from pathlib import Path
from statistics import fmean
from threading import Event, Thread
import time

import gradio as gr
import pynvml
import torch
from faster_whisper import WhisperModel

LINE_HEIGHT = 27
GPU_DEVICE_INDEX = 0
GPU_SAMPLE_INTERVAL = 0.1
COMPUTE_TYPE = os.getenv("COOL_WHISPER_COMPUTE_TYPE", "int8_float32")

assert torch.cuda.is_available(), "Please change your runtime type to GPU to enable fast generation."
gpu_properties = torch.cuda.get_device_properties(GPU_DEVICE_INDEX)

cool_whisper_model_card = "andybi7676/cool-whisper" # model card, will download the model form Hugging Face
cool_whisper_model = WhisperModel(
    cool_whisper_model_card, device="cuda", device_index=GPU_DEVICE_INDEX, compute_type=COMPUTE_TYPE
)

# whisper_model_card = "large-v2" # model card, will download the model form Hugging Face
# whisper_model = WhisperModel(whisper_model_card, device="cuda", compute_type="float32")
# model = WhisperModel(model_card, device="cpu", compute_type="float32")

logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)
logging.getLogger("faster_whisper").setLevel(logger.level)


@contextmanager
def sample_gpu():
    samples = []
    ready = Event()
    stop = Event()
    gpu_uuid = f"GPU-{gpu_properties.uuid}"

    def collect_samples():
        try:
            pynvml.nvmlInit()
            try:
                gpu = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
                power_available = True
                while True:
                    final_sample = stop.is_set()
                    utilization = pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu
                    memory_used = pynvml.nvmlDeviceGetMemoryInfo(gpu).used
                    power_watts = None
                    if power_available:
                        try:
                            power_watts = pynvml.nvmlDeviceGetPowerUsage(gpu) / 1000
                        except pynvml.NVMLError:
                            power_available = False
                    samples.append((utilization, memory_used, power_watts))
                    ready.set()
                    if final_sample:
                        break
                    stop.wait(GPU_SAMPLE_INTERVAL)
            finally:
                pynvml.nvmlShutdown()
        except pynvml.NVMLError as error:
            samples.clear()
            logger.warning("GPU benchmark unavailable: %s", error)
        finally:
            ready.set()

    sampler = Thread(target=collect_samples, daemon=True)
    sampler.start()
    try:
        ready.wait()
        yield samples
    finally:
        stop.set()
        sampler.join()


# Function to process the audio input
def process_audio(audio_fpath):
    if not audio_fpath:
        audio_fpath = "./test.wav"
        if not Path(audio_fpath).is_file():
            raise gr.Error("Upload or record audio to start the benchmark.")

    current_cool_whisper_transcript = ""
    with sample_gpu() as samples:
        start_time = time.perf_counter()
        # Use zh for zh-en code-switching in k2d-whisper.
        segments, info = cool_whisper_model.transcribe(
            audio_fpath, beam_size=5, language="zh", condition_on_previous_text=True, vad_filter=True
        )
        for segment in segments:
            new_transcript = "[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text)
            print(new_transcript)
            current_cool_whisper_transcript += new_transcript + "\n"
            yield current_cool_whisper_transcript, ""
        elapsed = time.perf_counter() - start_time

    benchmark = (
        f"GPU: {gpu_properties.name}\n"
        f"Compute type: {cool_whisper_model.model.compute_type}\n"
        f"Audio duration: {info.duration:.2f} s\n"
        f"Total processing time: {elapsed:.2f} s\n"
    )
    if info.duration > 0:
        benchmark += f"Real-time factor (processing / audio): {elapsed / info.duration:.3f}\n"

    if len(samples) >= 2:
        utilization, memory_used, power_watts = zip(*samples)
        # The first sample is taken before transcription starts.
        run_utilization = utilization[1:]
        run_power = [watts for watts in power_watts[1:] if watts is not None]
        mib = 1024**2
        benchmark += (
            f"GPU utilization (device-wide, sampled): {fmean(run_utilization):.1f}% avg, "
            f"{max(run_utilization)}% peak\n"
            f"VRAM used (device-wide, sampled): {memory_used[0] / mib:.0f} MiB at start, "
            f"{max(memory_used) / mib:.0f} MiB peak\n"
        )
        if len(run_power) == len(run_utilization):
            average_power = fmean(run_power)
            benchmark += (
                f"GPU power (device-wide, sampled): {average_power:.1f} W avg, {max(run_power):.1f} W peak\n"
                f"Estimated GPU energy: {average_power * elapsed:.1f} J"
            )
        else:
            benchmark += "GPU power and energy metrics unavailable."
    else:
        benchmark += "GPU telemetry unavailable."
    print(benchmark)
    current_cool_whisper_transcript += benchmark
    yield current_cool_whisper_transcript, ""
    # whisper large v2
    # start_time = time.time()
    # segments, info = whisper_model.transcribe(audio_fpath, beam_size=5, language="zh", condition_on_previous_text=True) # zh for zh-en code-switching in k2d-whisper
    # current_whisper_transcript = ""
    # for segment in segments:
    #     new_transcript = "[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text)
    #     print(new_transcript)
    #     current_whisper_transcript += new_transcript + "\n"
    #     yield current_cool_whisper_transcript, current_whisper_transcript
    # end_time = time.time()
    # print(f"Total processing time: {end_time -  start_time:.2f}") # calculate the overall processing time
    # current_whisper_transcript += f"Total processing time: {end_time -  start_time:.2f}"
    # yield current_cool_whisper_transcript, current_whisper_transcript

# Creating the Gradio interface
with gr.Blocks() as demo:
    with gr.Row():
        text1 = gr.Textbox(label="Cool-Whisper", lines=LINE_HEIGHT)
        text2 = gr.Textbox(label="Whisper-large-v2", lines=LINE_HEIGHT)
    
    with gr.Row():
        audio_input = gr.Audio(label="Audio Input", sources=["microphone", "upload"], type="filepath")

    # Button to submit
    submit_btn = gr.Button("Submit")
    
    # Linking button to audio processing function
    submit_btn.click(fn=process_audio, inputs=audio_input, outputs=[text1, text2])

# Launching the interface
demo.launch()
