from pathlib import Path
from collections import Counter
from statistics import median
import matplotlib.pyplot as plt

DATASET_PATH = Path(__file__).resolve().parents[2] / 'finalAssignment_musicDataset' 
FIGURE_PATH = '../report/figures/'

Path(FIGURE_PATH).mkdir(parents=True, exist_ok=True)

input_melodies_path = DATASET_PATH / 'inputMelodies.txt'
input_melodies_aug_path = DATASET_PATH / 'inputMelodiesAugmented.txt'

dataset = {
    'Input Melodies': input_melodies_path,
    'Input Melodies Augmented': input_melodies_aug_path
}

colours = {
    "Input Melodies": "skyblue",
    "Input Melodies Augmented": "plum"
}

def inspect_data(title, text):
    print(f"======Dataset: {title}======")
    print(f"Sample text: {text[:100]}")

    num_characters = len(text)
    lines = text.splitlines()
    num_lines = len(lines)
    symbols = ''.join(text.split())
    

    print(f"Length: {num_characters} characters")
    print(f"Number of Lines: {num_lines}")
    print("Number of musical symbols:", len(symbols))
    print("Unique musical symbols:", len(set(symbols)))

    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    print(f"Vocabulary size: {vocab_size}")
    print(f"Vocabulary: {chars}")

def plot_note_frequencies(text, name):
    notes = "CcDdEFfGgAaBR"
    counts = Counter(''.join(text.split()))
    total = sum(counts.values())
    percentages = [100 * counts[n] / total for n in notes]

    plt.bar(list(notes), percentages, alpha=0.5, color=colours[name])
    plt.title("Symbol frequencies")
    plt.xlabel("Musical symbol")
    plt.ylabel("Frequency (%)")
    plt.legend(fontsize=8)

def inspect_melody_lengths(text, name):
    lengths = [
        len(''.join(line.split()))
        for line in text.splitlines()
        if line.strip()
    ]

    print("Shortest melody:", min(lengths))
    print("Median melody length:", median(lengths))
    print("Longest melody:", max(lengths))

    plt.hist(lengths, color=colours[name], alpha=0.5, bins=range(0, 1000, 100), density=True)
    plt.title("Melody lengths")
    plt.xlabel("Length (musical symbols)")
    plt.ylabel("Density")
    plt.legend(fontsize=8)

def plot_note_jumps(text, name):
    pitches = {note: i for i, note in enumerate("CcDdEFfGgAaB")}
    jumps = []

    for line in text.splitlines():
        symbols = ''.join(line.split())

        for first, second in zip(symbols, symbols[1:]):
            if first in pitches and second in pitches:
                distance = abs(pitches[second] - pitches[first])
                jumps.append(min(distance, 12 - distance))

    counts = Counter(jumps)
    percentages = [100 * counts[i] / len(jumps) for i in range(7)]

    plt.bar(range(7), percentages, alpha=0.5, color=colours[name])
    plt.xticks(range(7))
    plt.xlabel("Distance (semitones)")
    plt.ylabel("Frequency (%)")
    plt.title("Pitch-class distances")
    plt.legend(fontsize=8)

# explore data

plt.figure(figsize=(15, 4))
for name, path in dataset.items():
    text = Path(path).read_text(encoding="utf-8")

    inspect_data(name, text)

    plt.subplot(1, 3, 1)
    plot_note_frequencies(text, name)

    plt.subplot(1, 3, 2)
    inspect_melody_lengths(text, name)

    plt.subplot(1, 3, 3)
    plot_note_jumps(text, name)

    print('----------')

plt.tight_layout()
plt.savefig(Path(FIGURE_PATH) / "data_exploration.png", dpi=300)
plt.show()

