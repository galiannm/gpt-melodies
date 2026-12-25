from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from math import exp
import random

import torch
from difflib import SequenceMatcher
from torch.nn import functional as F

import gpt

MODELS_PATH = Path(__file__).resolve().parent / "models" 
BASELINES_PATH = Path(__file__).resolve().parent / "baselines" 
FIGURES_PATH = Path(__file__).resolve().parents[1] / "report" / "figures"
Path(FIGURES_PATH).mkdir(exist_ok=True)

def load_model(name):
    config = results.loc[results["run"] == name].iloc[-1].to_dict()
    gpt.set_config(config)

    model = gpt.GPTLanguageModel().to(gpt.device)
    model.load_state_dict(torch.load(
        MODELS_PATH / name / "weights.pth",
        map_location=gpt.device, weights_only=True,
    ))
    return model.eval()

def compare_validation_loss(comparison):
    plt.figure(figsize=(8, 5))
    plt.barh(comparison["model"], comparison["val_loss"], color="plum")
    plt.gca().invert_yaxis()  # lowest loss at the top
    plt.xlabel("Validation cross-entropy loss")
    plt.title("Models and baselines")
    plt.tight_layout()
    plt.savefig(FIGURES_PATH / "validation_comparison.png", dpi=300)
    plt.show()

def compare_models(models):
    plt.figure(figsize=(8, 4))

    for name, colour in models.items():
        curve = pd.read_csv(MODELS_PATH / name / "curve.csv")

        plt.plot(curve["step"], curve["train_loss"],
                color=colour, label=f"{name}: train")
        plt.plot(curve["step"], curve["val_loss"],
                color=colour, linestyle="--", label=f"{name}: validation")

    plt.xlabel("Training step")
    plt.ylabel("Cross-entropy loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_PATH / "training_curves.png", dpi=300)
    plt.show()

def generate_song(models):
    generated_song = {}
    for name in models:
        gpt.set_config(gpt.CONFIGS[name])
        model = gpt.GPTLanguageModel().to(gpt.device).eval()
        weights = MODELS_PATH / name / "weights.pth"
        model.load_state_dict(torch.load(
            weights, map_location=gpt.device, weights_only=True
        ))

        song = gpt.decode(gpt.test_data.tolist()).splitlines()[0]
        prompt = song[:16]
        context = torch.tensor([gpt.encode(prompt)], device=gpt.device)

        torch.manual_seed(0)
        with torch.no_grad():
            output = model.generate(context, 64)

        continuation = gpt.decode(output[0].tolist())[16:].split("\n")[0]

        example = f"Prompt: {prompt}\nReference: {song[16:80]}\nGenerated: {continuation}"
        generated_song[name] = example
        (MODELS_PATH / name / "prompt_example.txt").write_text(example)
    return generated_song

def visualise_generated_song(generated_song):
    plt.figure(figsize=(14, 2 * len(generated_song)))
    for i, (name, example) in enumerate(generated_song.items()):
        plt.subplot(len(generated_song), 1, i + 1)
        plt.text(0, 0.5, example, fontfamily="monospace", va="center")
        plt.title(name)
        plt.axis("off")
    plt.tight_layout()
    plt.show()

def visualise_generated_songs_notes(generated_songs):
    notes = "CcDdEFfGgAaB"
    labels = ["R", "C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"]

    def draw(sequence, label, colour, start=0):
        is_reference = label == "Reference"

        plt.scatter(
            range(start, start + len(sequence)),
            [notes.find(note) for note in sequence],
            s=60 if is_reference else 22,
            facecolors="white" if is_reference else colour,
            edgecolors=colour, linewidths=1.5,
            label=label, zorder=3,
        )

    n = len(generated_songs)
    plt.figure(figsize=(14, 3 * n))

    for i, (name, example) in enumerate(generated_songs.items()):
        prompt, reference, generated = [
            line.split(": ", 1)[1] for line in example.splitlines()
        ]
        start = len(prompt)
        plt.subplot(n, 1, i + 1)

        for position, (ref, gen) in enumerate(zip(reference, generated), start=start):
            if ref != gen:
                plt.plot(
                    [position, position],
                    [notes.find(ref), notes.find(gen)],
                    color="grey", linestyle="--",
                    linewidth=0.6, alpha=0.5, zorder=1,
                )

        draw(prompt, "Prompt", "grey")
        draw(reference, "Reference", "lightblue", start)
        draw(generated, "Generated", "plum", start)

        plt.axvline(start - 0.5, color="grey", linestyle="--")
        plt.yticks(range(-1, 12), labels, fontsize=8)
        plt.ylim(-1.8, 12)
        plt.xlim(-1, start + max(len(reference), len(generated)))
        plt.title(name)
        plt.grid(axis="y", alpha=0.2)
        plt.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False)

    plt.xlabel("Symbol position")
    plt.tight_layout()
    plt.show()

@torch.no_grad()
def copying_test(name, n_samples=20, length=200, k=20):
    model = load_model(name)

    training = gpt.decode(gpt.train_data.tolist()).splitlines()
    train_pieces = {
        song[i:i + k]
        for song in training
        for i in range(len(song) - k + 1)
    }

    validation = [
        song[:length]
        for song in gpt.decode(gpt.val_data.tolist()).splitlines()
        if len(song) >= length
    ]
    real = random.Random(0).sample(validation, n_samples)

    torch.manual_seed(0)
    prompt = torch.tensor(
        [gpt.encode("\n")] * n_samples, device=gpt.device
    )
    output = model.generate(prompt, length)
    generated = [
        gpt.decode(sample.tolist())[1:].split("\n")[0]
        for sample in output
    ]

    # Match lengths if a generation ends early
    real = [ref[:len(gen)] for ref, gen in zip(real, generated)]

    rows = []
    for source, passages in [("Generated", generated), ("Real validation", real)]:
        pieces = [
            passage[i:i + k]
            for passage in passages
            for i in range(len(passage) - k + 1)
        ]
        matches = sum(piece in train_pieces for piece in pieces)

        rows.append({
            "source": source,
            "usable_passages": sum(len(p) >= k for p in passages),
            "pieces": len(pieces),
            "overlap_percent": 100 * matches / len(pieces) if pieces else float("nan"),
        })

    return pd.DataFrame(rows)

@torch.no_grad()
def test_context_benefit(name, n_targets=128):
    model = load_model(name)
    songs = [
        gpt.encode(song)
        for song in gpt.decode(gpt.val_data.tolist()).splitlines()
        if len(song) > 512
    ]

    rng = random.Random(1337)
    windows = []

    for _ in range(n_targets):
        song = rng.choice(songs)
        start = rng.randrange(len(song) - 512)
        windows.append(song[start:start + 513])

    windows = torch.tensor(windows, device=gpt.device)
    rows = []

    for history in (8, 16, 32, 64, 128, 256, 512):
        if history > gpt.block_size:
            continue

        total = 0.0
        for batch in windows.split(gpt.batch_size):
            logits, _ = model(batch[:, -history - 1:-1])
            total += F.cross_entropy(
                logits[:, -1], batch[:, -1], reduction="sum"
            ).item()

        rows.append({"history": history, "loss": total / len(windows)})

    return pd.DataFrame(rows)

results = pd.read_csv(MODELS_PATH / "results.csv")
results = results.drop_duplicates("run", keep="last")

models = results[["run", "val_loss"]].rename(columns={"run": "model"})
baselines = pd.read_csv(BASELINES_PATH / "baselines.csv")

comparison = pd.concat([models, baselines], ignore_index=True)
comparison = comparison.sort_values("val_loss")
compare_validation_loss(comparison)

comparison["val_perplexity"] = comparison["val_loss"].map(exp)

print(comparison.round(4).to_string(index=False))

# define which models to compare further
models = {
    "starter": "skyblue",
    "long_m_b512_lr_1e-3": "lightpink",
    "m_b512_drop_01": "plum"
}
compare_models(models)

for name in models:
    model = load_model(name)

generated_song = generate_song(models)
visualise_generated_song(generated_song)

visualise_generated_songs_notes(generated_song)


# chosen model
name = "m_b512_drop_01" #TODO: change

context_test = test_context_benefit(name)
print(context_test.round(4).to_string(index=False))

plt.bar(context_test["history"].astype(str), context_test["loss"], color="plum")
plt.xlabel("Number of preceding symbols")
plt.ylabel("Next-symbol cross-entropy")
plt.tight_layout()
plt.show()

# TODO:  check if this is the correct thing to do
copying = copying_test(name)
print(copying.round(3).to_string(index=False))


