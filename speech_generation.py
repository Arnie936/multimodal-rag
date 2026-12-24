
import os
import wave
from google import genai
from google.genai import types

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

dialogue = [
    ("Alex", "Hey Ryan! Have you finished watching Attack on Titan?"),
    ("Ryan", "Of course! I finished it last week. Honestly, I still can't stop thinking about the ending."),
    ("Alex", "Same here! I thought it was just another anime about humans fighting monsters, but the story was incredible."),
    ("Ryan", "Exactly! The mysteries surrounding the walls made everything interesting."),
    ("Alex", "My favourite character is definitely Levi Ackerman. His fighting skills are unbelievable!"),
    ("Ryan", "Levi is amazing, but my favourite is Erwin Smith. I respect his leadership and determination."),
    ("Alex", "His final charge against the Beast Titan was one of the most emotional scenes."),
    ("Ryan", "Absolutely! He inspired everyone to move forward."),
    ("Alex", "What do you think about Eren's character development?"),
    ("Ryan", "It was incredible. He started as a boy seeking revenge and eventually became someone obsessed with freedom."),
    ("Alex", "I understand his desire for freedom, but I don't agree with his decisions. The Rumbling was terrifying."),
    ("Ryan", "That's what makes this anime special. There are no simple heroes or villains."),
    ("Alex", "The biggest surprise was discovering humanity outside the walls."),
    ("Ryan", "Yes! It completely changed how we understood the story."),
    ("Alex", "What about Eren, Mikasa, and Armin's friendship?"),
    ("Ryan", "Their friendship was beautiful, but their different beliefs eventually separated them."),
    ("Alex", "The ending was heartbreaking, especially Mikasa's final decision."),
    ("Ryan", "I agree. It was emotional and unforgettable."),
    ("Alex", "I think Attack on Titan teaches us about freedom, hatred, and sacrifice."),
    ("Ryan", "Exactly! It's much more than an action anime."),
    ("Alex", "I wish I could watch it again for the first time!"),
    ("Ryan", "Maybe we should rewatch it together."),
    ("Alex", "Great idea! And I'm still supporting Levi!"),
    ("Ryan", "Of course! Humanity's strongest soldier!"),
]

parts = []

for speaker, text in dialogue:
    parts.append(
        types.Part(
            text=text,
            speech_metadata=types.SpeechMetadata(
                speaker=speaker
            )
        )
    )

response = client.models.generate_content(
    model="gemini-2.5-flash-preview-tts",
    contents=[
        types.Content(
            role="user",
            parts=parts
        )
    ],
    config=types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                speaker_voice_configs=[
                    types.SpeakerVoiceConfig(
                        speaker="Alex",
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name="Puck"
                            )
                        )
                    ),
                    types.SpeakerVoiceConfig(
                        speaker="Ryan",
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name="Charon"
                            )
                        )
                    )
                ]
            )
        )
    )
)

# Extract audio
audio = response.candidates[0].content.parts[0].inline_data.data

# Save WAV file
with wave.open("attack_on_titan_conversation.wav", "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(24000)
    wf.writeframes(audio)

print("Audio generated successfully!")
print("Saved: attack_on_titan_conversation.wav")
