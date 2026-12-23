# -*- coding: utf-8 -*-
"""
Copy of augmentMidiTranslations.py created by Giovanni Di Liberto

The original file transposes the data up to +5 and omits the original key 
This code add the original key and transposes to +11
"""
from pathlib import Path

DATASET_PATH = Path(__file__).resolve().parents[2] / 'finalAssignment_musicDataset' 
OUTPUT_PATH = Path(__file__).resolve().parent / "data"

Path(OUTPUT_PATH).mkdir(parents=True, exist_ok=True)

# List of notes in order
NOTES = ['C', 'c', 'D', 'd', 'E', 'F', 'f', 'G', 'g', 'A', 'a', 'B']

def translate_notes(notes, shift):
    translated_notes = []
    for note in notes:
        if note in NOTES:
            index = NOTES.index(note)
            new_index = (index + shift) % len(NOTES)
            translated_notes.append(NOTES[new_index])
        else:
            translated_notes.append(note)  # Keep the character as is if it's not a note
    return ''.join(translated_notes)

def augment_data(data):
    songs = data.splitlines()
    augmented = []

    for shift in range(len(NOTES)):
        for melody in songs:
            seq = ''.join(melody.split())
            seq = [
                note for i, note in enumerate(seq)
                if not (note == 'R' and i > 0 and seq[i - 1] == 'R')
            ]
            augmented.append(translate_notes(''.join(seq), shift))

    return '\n'.join(augmented) + '\n'

if __name__ == "__main__":
    text = (DATASET_PATH / "inputMelodies.txt").read_text(encoding="utf-8")
    output = Path(OUTPUT_PATH) / "inputMelodiesAugmentedFurther.txt"
    output.write_text(augment_data(text), encoding="utf-8")
    print(f"Saved to {output}")