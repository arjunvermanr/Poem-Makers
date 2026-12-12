"""
WritePoetry.py

Loads the neural network saved by TrainPoetry.py
and uses it to generate poetry.

Uses only Python standard-library modules and Tkinter.
"""

import json
import math
import random
import re
import tkinter as tk

from pathlib import Path
from tkinter import ttk, messagebox, filedialog


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

FOLDER = Path(__file__).resolve().parent

MODEL_FILE = FOLDER / "Trained"

WORD_PATTERN = re.compile(
    r"[A-Za-z]+(?:'[A-Za-z]+)?"
)


# --------------------------------------------------
# POETRY STRUCTURES
# --------------------------------------------------

POEM_TYPES = {

    "Ballad": {
        "syllables": [8, 6, 8, 6],
        "rhyme": "ABCB",
        "stanza": 4
    },

    "Ode": {
        "syllables": [10, 10, 10, 10],
        "rhyme": "ABAB",
        "stanza": 4
    },

    "Shakespearean Sonnet": {
        "syllables": [10] * 14,
        "rhyme": "ABABCDCDEFEFGG",
        "stanza": 4,
        "fixed": 14
    },

    "Petrarchan Sonnet": {
        "syllables": [10] * 14,
        "rhyme": "ABBAABBACDECDE",
        "stanza": 8,
        "fixed": 14
    },

    "Haiku": {
        "syllables": [5, 7, 5],
        "rhyme": "",
        "stanza": 0,
        "fixed": 3
    },

    "Limerick": {
        "syllables": [8, 8, 5, 5, 8],
        "rhyme": "AABBA",
        "stanza": 5,
        "fixed": 5
    },

    "Elegy": {
        "syllables": [10, 10, 10, 10],
        "rhyme": "ABAB",
        "stanza": 4
    },

    "Villanelle": {
        "syllables": [10] * 19,
        "rhyme": "ABA" * 5 + "ABAA",
        "stanza": 3,
        "fixed": 19
    },

    "Blank Verse": {
        "syllables": [10],
        "rhyme": "",
        "stanza": 0
    },

    "Free Verse": {
        "syllables": [],
        "rhyme": "",
        "stanza": 0
    },

    "Lyric": {
        "syllables": [8, 8, 8, 8],
        "rhyme": "ABAB",
        "stanza": 4
    },

    "Epic": {
        "syllables": [10],
        "rhyme": "",
        "stanza": 0
    },

    "Couplets": {
        "syllables": [10, 10],
        "rhyme": "AA",
        "stanza": 2
    }

}


# --------------------------------------------------
# SYLLABLE COUNTING
# --------------------------------------------------

SYLLABLE_EXCEPTIONS = {

    "every": 2,
    "different": 3,
    "evening": 2,
    "beautiful": 3,
    "poetry": 3,
    "poem": 2,
    "hour": 1,
    "our": 1,
    "fire": 1,
    "flower": 2,
    "power": 2,
    "heaven": 2,
    "family": 3,
    "memory": 3,
    "history": 3,
    "silence": 2,
    "violence": 3,
    "tired": 1,
    "camera": 3,
    "chocolate": 2,
    "interest": 2,
    "interesting": 3,
    "business": 2,
    "rhythm": 2,
    "world": 1,
    "people": 2,
    "toward": 2,
    "towards": 1,
    "poet": 2,
    "nature": 2,
    "sure": 1,
    "ocean": 2,
    "idea": 3,
    "being": 2,
    "doing": 2,
    "going": 2

}


def syllables(word):

    word = re.sub(
        r"[^a-z]",
        "",
        word.lower()
    )

    if not word:
        return 0

    if word in SYLLABLE_EXCEPTIONS:
        return SYLLABLE_EXCEPTIONS[word]

    if len(word) <= 3:
        return 1

    groups = re.findall(
        r"[aeiouy]+",
        word
    )

    count = len(groups)

    # Silent e.

    if word.endswith("e") and not word.endswith(
        ("le", "ye")
    ) and count > 1:

        count -= 1

    # Common -ed endings.

    if word.endswith("ed") and len(word) > 4:

        if not word.endswith(("ted", "ded")):
            count -= 1

    # Common -es endings.

    if word.endswith("es") and len(word) > 4:

        if not word.endswith(
            ("ses", "xes", "zes", "ches", "shes")
        ):

            count -= 1

    if (
        word.endswith("le")
        and len(word) > 2
        and word[-3] not in "aeiouy"
    ):

        count += 1

    return max(1, count)


def count_syllables(text):

    words = WORD_PATTERN.findall(text)

    return sum(
        syllables(word)
        for word in words
    )


# --------------------------------------------------
# STRESS AND METRE
# --------------------------------------------------

FUNCTION_WORDS = {

    "a", "an", "the", "and", "or",
    "but", "if", "to", "of", "in",
    "on", "at", "by", "for", "from",
    "with", "as", "is", "are", "was",
    "were", "be", "been", "it", "that",
    "this", "my", "your", "his", "her",
    "our", "their", "i", "you", "we",
    "they", "he", "she", "me", "him",
    "them", "us", "can", "could",
    "would", "should", "will", "shall",
    "may", "might"

}


def stress_pattern(text):

    pattern = []

    for word in WORD_PATTERN.findall(text):

        word = word.lower()

        count = syllables(word)

        if word in FUNCTION_WORDS:

            pattern.extend([0] * count)

        elif count == 1:

            pattern.append(1)

        elif word.endswith(
            ("tion", "sion", "ic", "ity", "ical", "ious")
        ):

            pattern.extend(
                [0] * max(0, count - 2) + [1, 0]
            )

        elif word.endswith(
            ("ee", "eer", "ese", "ette")
        ):

            pattern.extend(
                [0] * (count - 1) + [1]
            )

        else:

            pattern.extend(
                [1] + [0] * (count - 1)
            )

    return pattern


def metre_penalty(text, target):

    # Approximate iambic pentameter:
    # Unstressed, stressed, repeated five times.

    if target != 10:
        return 0

    actual = stress_pattern(text)

    expected = [
        i % 2
        for i in range(10)
    ]

    penalty = 0

    for a, b in zip(actual[:10], expected):

        if a != b:
            penalty += 1

    penalty += abs(len(actual) - 10)

    return penalty


# --------------------------------------------------
# RHYME DETECTION
# --------------------------------------------------

def last_word(text):

    words = WORD_PATTERN.findall(text)

    if not words:
        return ""

    return words[-1].lower()


def rhyme_part(word):

    word = re.sub(
        r"[^a-z]",
        "",
        word.lower()
    )

    groups = list(
        re.finditer(r"[aeiouy]+", word)
    )

    if not groups:
        return word[-2:]

    return word[groups[-1].start():]


def rhyme_score(word1, word2):

    a = rhyme_part(word1)
    b = rhyme_part(word2)

    if not a or not b:
        return 0

    if a == b:
        return 3

    if len(a) >= 2 and len(b) >= 2:

        if a[-2:] == b[-2:]:
            return 2

    if a[-1:] == b[-1:]:
        return 1

    return 0


# --------------------------------------------------
# NEURAL NETWORK
# --------------------------------------------------

class PoetryNetwork:

    def __init__(self):

        with open(
            MODEL_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            self.data = json.load(file)

        if self.data.get("version") != 1:

            raise ValueError(
                "Unsupported model version. "
                "Train the network again."
            )

        self.vocabulary = self.data["vocabulary"]

        self.word_to_id = {

            word: index

            for index, word in enumerate(
                self.vocabulary
            )

        }

        self.input_vectors = self.data["input_vectors"]

        self.output_vectors = self.data["output_vectors"]

        self.dimensions = self.data["dimensions"]

        self.start_id = self.word_to_id["<start>"]

        self.end_id = self.word_to_id["<end>"]

        self.unknown_id = self.word_to_id["<unk>"]

    @staticmethod
    def sigmoid(value):

        if value < -15:
            return 0

        if value > 15:
            return 1

        return 1 / (
            1 + math.exp(-value)
        )

    def predict(self, context):

        if not context:

            context = [self.start_id]

        # Average the preceding word embeddings.

        vector = [
            0.0
        ] * self.dimensions

        context = context[-2:]

        for word_id in context:

            embedding = self.input_vectors[word_id]

            for i in range(self.dimensions):

                vector[i] += embedding[i]

        for i in range(self.dimensions):

            vector[i] /= len(context)

        # Calculate scores for every vocabulary word.

        scores = []

        for word_id, output in enumerate(
            self.output_vectors
        ):

            if word_id in (
                self.start_id,
                self.unknown_id
            ):

                scores.append(-1e9)

                continue

            score = sum(
                vector[i] * output[i]
                for i in range(self.dimensions)
            )

            scores.append(score)

        # Softmax.

        maximum = max(scores)

        temperature = 0.75

        probabilities = [

            math.exp(
                max(
                    -30,
                    (score - maximum) / temperature
                )
            )

            for score in scores

        ]

        total = sum(probabilities)

        return [
            p / total
            for p in probabilities
        ]

    def next_word(self, context, used):

        probabilities = self.predict(context)

        # Discourage immediate repetition.

        for word_id in used[-2:]:

            if word_id not in (
                self.start_id,
                self.end_id
            ):

                probabilities[word_id] *= 0.12

        total = sum(probabilities)

        if total <= 0:
            return self.end_id

        probabilities = [
            p / total
            for p in probabilities
        ]

        return random.choices(
            range(len(probabilities)),
            weights=probabilities,
            k=1
        )[0]

    def generate_candidate(
        self,
        topic,
        target=None,
        max_words=18,
        rhyme_word=""
    ):

        topic_words = [
            word.lower()
            for word in WORD_PATTERN.findall(topic)
        ]

        context = [

            self.word_to_id.get(
                word,
                self.unknown_id
            )

            for word in topic_words[-2:]

        ]

        if not context or all(
            word == self.unknown_id
            for word in context
        ):

            context = [self.start_id]

        output = []

        used = []

        for _ in range(max_words):

            word_id = self.next_word(
                context,
                used
            )

            if word_id == self.end_id:
                break

            word = self.vocabulary[word_id]

            if word.startswith("<"):
                continue

            output.append(word)

            used.append(word_id)

            context.append(word_id)

            context = context[-2:]

            if target:

                current_count = count_syllables(
                    " ".join(output)
                )

                if current_count >= target + 2:
                    break
        if rhyme_word and output:

            rhyming_words = [
                word for word in self.vocabulary
                if word.isalpha()
                and rhyme_score(word, rhyme_word) >= 2
            ]

            if rhyming_words:
                output[-1] = random.choice(rhyming_words)
        line = " ".join(output).strip()

        if not line:
            return ""

        line = line[0].upper() + line[1:]

        if line[-1] not in ".!?":
            line += "."

        return line

    def generate_line(
        self,
        topic,
        target=None,
        rhyme_word=""
    ):

        candidates = []

        # Generate several candidates and evaluate them.

        for _ in range(25):

            line = self.generate_candidate(
                topic,
                target,
                rhyme_word=rhyme_word
            )

            if not line:
                continue

            score = 0

            # Topic relevance.

            topic_words = set(
                w.lower()
                for w in WORD_PATTERN.findall(topic)
            )

            line_words = set(
                w.lower()
                for w in WORD_PATTERN.findall(line)
            )

            score += len(
                topic_words.intersection(line_words)
            ) * 2

            # Syllable count.

            if target:

                difference = abs(
                    count_syllables(line) - target
                )

                score -= difference * 2.5

                # Prefer iambic rhythm for 10-syllable lines.

                score -= metre_penalty(
                    line,
                    target
                ) * 0.22

            # Rhyme.

            if rhyme_word:

                score += rhyme_score(
                    last_word(line),
                    rhyme_word
                ) * 2.2

            score += random.random()

            candidates.append(
                (score, line)
            )

        if not candidates:

            return topic.capitalize() + "."

        candidates.sort(
            key=lambda item: item[0],
            reverse=True
        )

        # Choose randomly among the best candidates.

        best = candidates[:4]

        return random.choice(best)[1]


# --------------------------------------------------
# POEM GENERATION
# --------------------------------------------------

def create_poem(
    model,
    topic,
    poem_type,
    requested_length
):

    rules = POEM_TYPES[poem_type]

    pattern = rules["syllables"]

    rhyme_scheme = rules["rhyme"]

    stanza_size = rules["stanza"]

    # Fixed-length poetic forms.

    length = rules.get(
        "fixed",
        requested_length
    )

    length = max(
        1,
        min(100, length)
    )

    rhyme_endings = {}

    lines = []

    refrain_a = None

    refrain_b = None

    for i in range(length):

        # Villanelle refrains.

        if poem_type == "Villanelle":

            if i in (9, 18) and refrain_a:

                lines.append(refrain_a)

                continue

            if i in (8, 17) and refrain_b:

                lines.append(refrain_b)

                continue

        # Determine syllable count.

        if pattern:

            target = pattern[
                i % len(pattern)
            ]

        else:

            target = None

        # Determine rhyme letter.

        if rhyme_scheme:

            letter = rhyme_scheme[
                i % len(rhyme_scheme)
            ]

        else:

            letter = ""

        # Find the ending word for this rhyme group.

        rhyme_word = rhyme_endings.get(
            letter,
            ""
        )

        # Generate line.

        line = model.generate_line(
            topic,
            target,
            rhyme_word
        )

        # Store the first ending for each rhyme group.

        if letter and letter not in rhyme_endings:

            rhyme_endings[letter] = last_word(line)

        if poem_type == "Villanelle":

            if i == 0:
                refrain_a = line

            elif i == 1:
                refrain_b = line

        lines.append(line)

    # Arrange into stanzas.

    if stanza_size:

        stanzas = []

        for i in range(
            0,
            len(lines),
            stanza_size
        ):

            stanzas.append(
                "\n".join(
                    lines[i:i + stanza_size]
                )
            )

        return "\n\n".join(stanzas)

    return "\n".join(lines)


# --------------------------------------------------
# TKINTER INTERFACE
# --------------------------------------------------

class PoetryInterface:

    def __init__(self, root):

        self.root = root

        root.title("Neural Poetry Writer")

        root.geometry("900x720")

        root.minsize(650, 550)

        self.model = None

        frame = ttk.Frame(
            root,
            padding=15
        )

        frame.pack(
            fill="both",
            expand=True
        )

        ttk.Label(
            frame,
            text="Neural Poetry Writer",
            font=("Arial", 20, "bold")
        ).pack(anchor="w")

        ttk.Label(
            frame,
            text="Create poetry using your trained neural network."
        ).pack(anchor="w", pady=(2, 15))

        # Settings.

        settings = ttk.LabelFrame(
            frame,
            text="Poem settings",
            padding=10
        )

        settings.pack(
            fill="x"
        )

        ttk.Label(
            settings,
            text="Poem type:"
        ).grid(
            row=0,
            column=0,
            sticky="w"
        )

        self.type_var = tk.StringVar(
            value="Ballad"
        )

        self.type_box = ttk.Combobox(
            settings,
            textvariable=self.type_var,
            values=list(POEM_TYPES.keys()),
            state="readonly",
            width=27
        )

        self.type_box.grid(
            row=1,
            column=0,
            sticky="ew",
            padx=(0, 15),
            pady=5
        )

        self.type_box.bind(
            "<<ComboboxSelected>>",
            self.update_type
        )

        ttk.Label(
            settings,
            text="Length (lines):"
        ).grid(
            row=0,
            column=1,
            sticky="w"
        )

        self.length_var = tk.IntVar(
            value=16
        )

        self.length_box = ttk.Spinbox(
            settings,
            from_=1,
            to=100,
            textvariable=self.length_var,
            width=8
        )

        self.length_box.grid(
            row=1,
            column=1,
            sticky="w",
            pady=5
        )

        ttk.Label(
            settings,
            text="Topic:"
        ).grid(
            row=2,
            column=0,
            columnspan=2,
            sticky="w"
        )

        self.topic_var = tk.StringVar()

        self.topic_entry = ttk.Entry(
            settings,
            textvariable=self.topic_var
        )

        self.topic_entry.grid(
            row=3,
            column=0,
            columnspan=3,
            sticky="ew",
            pady=5
        )

        self.topic_entry.insert(
            0,
            "The passage of time"
        )

        self.description = tk.StringVar()

        ttk.Label(
            settings,
            textvariable=self.description,
            wraplength=750
        ).grid(
            row=4,
            column=0,
            columnspan=3,
            sticky="w",
            pady=5
        )

        settings.columnconfigure(
            0,
            weight=1
        )

        settings.columnconfigure(
            2,
            weight=1
        )

        # Buttons.

        buttons = ttk.Frame(frame)

        buttons.pack(
            fill="x",
            pady=10
        )

        self.generate_button = ttk.Button(
            buttons,
            text="Generate poem",
            command=self.generate
        )

        self.generate_button.pack(
            side="left"
        )

        ttk.Button(
            buttons,
            text="Save poem",
            command=self.save_poem
        ).pack(
            side="left",
            padx=8
        )

        ttk.Button(
            buttons,
            text="Clear",
            command=self.clear
        ).pack(
            side="left"
        )

        # Status.

        self.status = tk.StringVar(
            value="Loading trained network..."
        )

        ttk.Label(
            frame,
            textvariable=self.status
        ).pack(
            anchor="w",
            pady=5
        )

        # Poem output.

        output = ttk.LabelFrame(
            frame,
            text="Your poem",
            padding=8
        )

        output.pack(
            fill="both",
            expand=True
        )

        self.text = tk.Text(
            output,
            wrap="word",
            font=("Georgia", 12),
            padx=10,
            pady=10
        )

        scrollbar = ttk.Scrollbar(
            output,
            orient="vertical",
            command=self.text.yview
        )

        self.text.configure(
            yscrollcommand=scrollbar.set
        )

        self.text.pack(
            side="left",
            fill="both",
            expand=True
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )

        self.update_type()

        self.root.after(
            100,
            self.load_model
        )

    def update_type(self, event=None):

        name = self.type_var.get()

        rules = POEM_TYPES[name]

        description = (
            f"Syllables: {rules['syllables'] or 'Flexible'} | "
            f"Rhyme: {rules['rhyme'] or 'None required'}"
        )

        self.description.set(description)

        fixed = rules.get("fixed")

        if fixed:

            self.length_var.set(fixed)

            self.length_box.configure(
                state="disabled"
            )

        else:

            self.length_box.configure(
                state="normal"
            )

    def load_model(self):

        try:

            if not MODEL_FILE.exists():

                raise FileNotFoundError(
                    "Trained was not found. "
                    "Run TrainPoetry.py first."
                )

            self.model = PoetryNetwork()

            metadata = self.model.data

            self.status.set(
                f"Network loaded. "
                f"Training epochs: {metadata['epochs']} | "
                f"Training lines: {metadata['training_lines']:,}"
            )

        except Exception as error:

            self.status.set(
                "Could not load the network."
            )

            messagebox.showerror(
                "Model error",
                str(error)
            )

    def generate(self):

        if self.model is None:

            messagebox.showwarning(
                "Network unavailable",
                "Train the network first."
            )

            return

        topic = self.topic_var.get().strip()

        if not topic:

            messagebox.showwarning(
                "Missing topic",
                "Please enter a topic."
            )

            return

        try:

            length = int(
                self.length_var.get()
            )

            if not 1 <= length <= 100:
                raise ValueError

        except (ValueError, tk.TclError):

            messagebox.showerror(
                "Invalid length",
                "Choose a length between 1 and 100."
            )

            return

        self.generate_button.configure(
            state="disabled"
        )

        self.status.set(
            "Generating poem..."
        )

        self.root.update_idletasks()

        try:

            poem = create_poem(
                self.model,
                topic,
                self.type_var.get(),
                length
            )

            self.text.delete(
                "1.0",
                "end"
            )

            self.text.insert(
                "1.0",
                poem
            )

            self.status.set(
                "Poem generated. "
                "Syllable and rhyme checks are approximate."
            )

        except Exception as error:

            messagebox.showerror(
                "Generation error",
                str(error)
            )

            self.status.set(
                "Generation failed."
            )

        finally:

            self.generate_button.configure(
                state="normal"
            )

    def save_poem(self):

        poem = self.text.get(
            "1.0",
            "end-1c"
        ).strip()

        if not poem:

            messagebox.showinfo(
                "Nothing to save",
                "Generate a poem first."
            )

            return

        filename = filedialog.asksaveasfilename(

            defaultextension=".txt",

            initialfile="poem.txt",

            filetypes=[
                ("Text files", "*.txt"),
                ("All files", "*.*")
            ]

        )

        if filename:

            with open(
                filename,
                "w",
                encoding="utf-8"
            ) as file:

                file.write(poem)

            self.status.set(
                f"Saved poem to {filename}"
            )

    def clear(self):

        self.text.delete(
            "1.0",
            "end"
        )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    root = tk.Tk()

    PoetryInterface(root)

    root.mainloop()


if __name__ == "__main__":

    main()