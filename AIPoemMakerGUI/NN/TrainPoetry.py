"""
TrainPoetry.py

Trains a small neural poetry language model from TrainingData.txt.
Saves the trained network as a file named "Trained".

Uses only Python standard-library modules and Tkinter.
"""

import json
import math
import random
import re
import tkinter as tk

from pathlib import Path
from collections import Counter
from tkinter import ttk, messagebox


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

FOLDER = Path(__file__).resolve().parent

DATA_FILE = FOLDER / "TrainingData.txt"
MODEL_FILE = FOLDER / "Trained"

DIMENSIONS = 32
MAX_VOCABULARY = 1500
CONTEXT_WINDOW = 2
NEGATIVE_SAMPLES = 5
LEARNING_RATE = 0.025


# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------

WORD_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

TOKEN_PATTERN = re.compile(
    r"[A-Za-z]+(?:'[A-Za-z]+)?|[.,!?;:]"
)


def clean_line(line):

    line = line.replace("\ufeff", "").strip()

    if not line:
        return ""

    # Remove common annotations.
    line = re.sub(r"\[[^\]]*\]", " ", line)
    line = re.sub(r"\{[^}]*\}", " ", line)
    line = re.sub(r"<[^>]*>", " ", line)

    # Remove numbering.
    line = re.sub(
        r"^\s*(?:\d+[\.\):]|[-*•])\s*",
        "",
        line
    )

    line = re.sub(r"\s+", " ", line).strip()

    if not line:
        return ""

    if re.search(r"https?://|www\.", line, re.I):
        return ""

    if re.match(
        r"^(copyright|contents|published by|all rights reserved)\b",
        line,
        re.I
    ):
        return ""

    words = WORD_PATTERN.findall(line)

    if len(words) < 3 or len(words) > 40:
        return ""

    if line.isupper() and len(words) < 8:
        return ""

    return line


# --------------------------------------------------
# NEURAL NETWORK MATHEMATICS
# --------------------------------------------------

def sigmoid(x):

    if x < -15:
        return 0.0

    if x > 15:
        return 1.0

    return 1 / (1 + math.exp(-x))


def dot(a, b):

    return sum(x * y for x, y in zip(a, b))


# --------------------------------------------------
# NEURAL NETWORK TRAINER
# --------------------------------------------------

class PoetryTrainer:

    def __init__(self, status_callback):

        self.status = status_callback

    def read_data(self):

        if not DATA_FILE.exists():

            raise FileNotFoundError(
                "TrainingData.txt was not found."
            )

        lines = []

        with open(
            DATA_FILE,
            "r",
            encoding="utf-8-sig",
            errors="replace"
        ) as file:

            for raw_line in file:

                line = clean_line(raw_line)

                if line:
                    lines.append(line)

        if not lines:

            raise ValueError(
                "No usable poetry was found in TrainingData.txt."
            )

        return lines

    def train(self, epochs):

        lines = self.read_data()

        self.status(
            f"Processing {len(lines):,} poetry lines..."
        )

        tokenised = []

        for line in lines:

            tokens = [
                token.lower()
                for token in TOKEN_PATTERN.findall(line)
            ]

            if tokens:
                tokenised.append(tokens)

        # Build vocabulary.

        frequencies = Counter(
            token
            for line in tokenised
            for token in line
        )

        vocabulary = [
            "<unk>",
            "<start>",
            "<end>"
        ]

        for word, count in frequencies.most_common(
            MAX_VOCABULARY - 3
        ):

            if count >= 2:
                vocabulary.append(word)

        word_to_id = {
            word: index
            for index, word in enumerate(vocabulary)
        }

        encoded = []

        for line in tokenised:

            encoded.append([
                word_to_id.get(word, 0)
                for word in line
            ])

        # Prepare training pairs.
        # Each word learns from the preceding words.

        pairs = []

        for line in encoded:

            sequence = [
                word_to_id["<start>"]
            ] + line + [
                word_to_id["<end>"]
            ]

            for i in range(len(sequence)):

                for offset in range(1, CONTEXT_WINDOW + 1):

                    if i - offset >= 0:

                        context = sequence[i - offset]

                        target = sequence[i]

                        pairs.append((context, target))

        if not pairs:

            raise ValueError(
                "Not enough training data."
            )

        # Negative sampling distribution.

        frequencies_for_noise = [
            max(1, frequencies.get(word, 1)) ** 0.75
            for word in vocabulary
        ]

        # Give special tokens a small sampling weight.
        total = sum(frequencies_for_noise)

        noise = [
            value / total
            for value in frequencies_for_noise
        ]

        # Initialise embedding matrices.

        size = len(vocabulary)

        scale = 0.5 / DIMENSIONS

        input_vectors = [
            [
                random.uniform(-scale, scale)
                for _ in range(DIMENSIONS)
            ]
            for _ in range(size)
        ]

        output_vectors = [
            [0.0] * DIMENSIONS
            for _ in range(size)
        ]

        # Training.

        for epoch in range(epochs):

            random.shuffle(pairs)

            total_loss = 0.0

            rate = LEARNING_RATE * (
                1 - 0.5 * epoch / max(1, epochs)
            )

            for number, (context_id, target_id) in enumerate(
                pairs, start=1
            ):

                input_vector = input_vectors[context_id]

                samples = [
                    (target_id, 1)
                ]

                # Generate negative examples.

                for _ in range(NEGATIVE_SAMPLES):

                    negative_id = random.choices(
                        range(size),
                        weights=noise,
                        k=1
                    )[0]

                    if negative_id == target_id:

                        negative_id = random.randrange(size)

                    samples.append(
                        (negative_id, 0)
                    )

                input_gradient = [
                    0.0
                ] * DIMENSIONS

                # Update embeddings.

                for sample_id, expected in samples:

                    output_vector = output_vectors[sample_id]

                    prediction = sigmoid(
                        dot(input_vector, output_vector)
                    )

                    error = expected - prediction

                    total_loss -= math.log(
                        max(
                            1e-9,
                            prediction if expected else 1 - prediction
                        )
                    )

                    for d in range(DIMENSIONS):

                        input_gradient[d] += (
                            error * output_vector[d]
                        )

                        output_vector[d] += (
                            rate * error * input_vector[d]
                        )

                for d in range(DIMENSIONS):

                    input_vector[d] += (
                        rate * input_gradient[d]
                    )

                if number % 3000 == 0:

                    self.status(
                        f"Epoch {epoch + 1}/{epochs}: "
                        f"{number:,}/{len(pairs):,} pairs"
                    )

            self.status(
                f"Finished epoch {epoch + 1}/{epochs}. "
                f"Average loss: {total_loss / len(pairs):.4f}"
            )

        # Save network.

        model = {

            "version": 1,

            "dimensions": DIMENSIONS,

            "vocabulary": vocabulary,

            "input_vectors": input_vectors,

            "output_vectors": output_vectors,

            "training_lines": len(lines),

            "training_pairs": len(pairs),

            "epochs": epochs

        }

        temporary_file = MODEL_FILE.with_suffix(".tmp")

        with open(
            temporary_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                model,
                file,
                separators=(",", ":")
            )

        temporary_file.replace(MODEL_FILE)

        return len(lines), size, len(pairs)


# --------------------------------------------------
# TKINTER INTERFACE
# --------------------------------------------------

class TrainerInterface:

    def __init__(self, root):

        self.root = root

        root.title("Poetry Neural Network Trainer")

        root.geometry("550x310")

        root.resizable(False, False)

        frame = ttk.Frame(
            root,
            padding=20
        )

        frame.pack(fill="both", expand=True)

        ttk.Label(
            frame,
            text="Poetry Neural Network Trainer",
            font=("Arial", 16, "bold")
        ).pack(anchor="w")

        ttk.Label(
            frame,
            text="Train a neural network using TrainingData.txt."
        ).pack(anchor="w", pady=10)

        ttk.Label(
            frame,
            text="Number of epochs:"
        ).pack(anchor="w")

        self.epochs = tk.IntVar(value=10)

        ttk.Spinbox(
            frame,
            from_=1,
            to=1000,
            textvariable=self.epochs,
            width=10
        ).pack(anchor="w", pady=5)

        self.status = tk.StringVar(
            value="Ready."
        )

        ttk.Label(
            frame,
            textvariable=self.status,
            wraplength=500
        ).pack(anchor="w", pady=15)

        self.progress = ttk.Progressbar(
            frame,
            mode="indeterminate"
        )

        self.progress.pack(fill="x", pady=5)

        self.button = ttk.Button(
            frame,
            text="Train and save",
            command=self.start_training
        )

        self.button.pack(anchor="w", pady=10)

    def update_status(self, message):

        self.status.set(message)

        self.root.update_idletasks()

    def start_training(self):

        try:

            epochs = int(self.epochs.get())

            if epochs < 1 or epochs > 1000:
                raise ValueError

        except (ValueError, tk.TclError):

            messagebox.showerror(
                "Invalid epochs",
                "Enter a number between 1 and 1000."
            )

            return

        self.button.configure(state="disabled")

        self.progress.start(10)

        try:

            trainer = PoetryTrainer(
                self.update_status
            )

            lines, vocabulary, pairs = trainer.train(
                epochs
            )

            self.update_status(
                f"Training complete! Model saved as Trained.\n"
                f"Lines: {lines:,}\n"
                f"Vocabulary: {vocabulary:,}\n"
                f"Training pairs: {pairs:,}"
            )

            messagebox.showinfo(
                "Training complete",
                "The neural network has been saved as 'Trained'."
            )

        except Exception as error:

            messagebox.showerror(
                "Training error",
                str(error)
            )

            self.update_status("Training failed.")

        finally:

            self.progress.stop()

            self.button.configure(state="normal")


def main():

    root = tk.Tk()

    TrainerInterface(root)

    root.mainloop()


if __name__ == "__main__":

    main()