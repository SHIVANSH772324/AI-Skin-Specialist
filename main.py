from doctor_brain import brain_of_the_doctor
from doctor_voice import convert_text_to_doctor_audio
from patient_voice import transcribe_patient_voice

from pathlib import Path
import gradio as gr

def process_inputs(audio_filepath, image_filepath):
    if not audio_filepath:
        raise gr.Error("Please record or upload your voice description first.")

    patient_text = transcribe_patient_voice(audio_filepath)

    doctor_text = brain_of_the_doctor(
        patient_text=patient_text,
        image_filepath=image_filepath,
    )
    doctor_audio = convert_text_to_doctor_audio(doctor_text)

    return patient_text, doctor_text, str(Path(doctor_audio))

iface=gr.Interface(
    fn=process_inputs,
    inputs=[
        gr.Audio(sources=["microphone","upload"], type="filepath", label="Patient Voice"),
        gr.Image(type="filepath", label="Patient Image")
    ],
    outputs=[
        gr.Textbox(label="Speech to Text"),
        gr.Textbox(label="Doctor's Response"),
        gr.Audio(label="Doctor's Voice")
    ],
    title="AI Doctor with Vision and Voice"
)

if __name__ == "__main__":
    iface.launch(debug=True)