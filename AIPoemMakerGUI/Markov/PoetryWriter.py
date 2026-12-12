"""
Poetry Writer - standard-library-only Tkinter application.

Place TrainingData.txt beside this script. The first run trains a lightweight
word-transition model and caches it as poetry_model.json. Later runs reuse
the cache unless TrainingData.txt has changed.

This is a statistical text generator, not a neural language model. Its
syllable and rhyme checks are approximate because English pronunciation
cannot always be inferred from spelling.
"""

import json
import math
import os
import random
import re
import tkinter as tk
from collections import Counter, defaultdict
from tkinter import ttk, filedialog, messagebox
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
TRAINING_FILE = APP_DIR / "TrainingData.txt"
MODEL_FILE = APP_DIR / "poetry_model.json"

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[.,!?;:—-]")
COMMON_WORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "of", "to", "in",
    "on", "at", "by", "for", "from", "with", "as", "is", "are", "was",
    "were", "be", "been", "being", "it", "its", "i", "you", "he", "she",
    "we", "they", "my", "your", "his", "her", "our", "their", "this",
    "that", "these", "those", "not", "no", "so", "too", "very", "than",
    "when", "where", "who", "what", "which", "how", "all", "one", "two",
    "into", "out", "up", "down", "over", "under", "through", "there",
    "here", "now", "then", "do", "does", "did", "have", "has", "had",
    "will", "would", "could", "should", "may", "might", "can", "shall",
    "me", "him", "them", "us", "am", "o", "oh"
}

# A small pronunciation exception dictionary improves common English counts.
SYLLABLE_EXCEPTIONS = {
    " a ": 1, " every ": 2, " different ": 3, " evening ": 2,
    " beautiful ": 3, " poetry ": 3, " poem ": 2, " hour ": 1,
    " our ": 1, " fire ": 1, " flower ": 2, " power ": 2,
    " heaven ": 2, " even ": 2, " given ": 2, " seven ": 2,
    " several ": 3, " family ": 3, " memory ": 3, " history ": 3,
    " silence ": 2, " violence ": 3, " tired ": 1, " every ": 2,
    " camera ": 3, " chocolate ": 2, " interest ": 2, " interesting ": 3,
    " business ": 2, " different ": 3, " rhythm ": 2, " world ": 1,
    " people ": 2, " hourglass ": 2, " toward ": 2, " towards ": 1,
    " poet ": 2, " nature ": 2, " sure ": 1, " being ": 2,
    " doing ": 2, " going ": 2, " ocean ": 2, " idea ": 3,
    " every ": 2, " poem's ": 2
}

POEM_TYPES = {
    "Ballad": {
        "description": "Quatrains with an alternating 8/6 syllable pulse; usually ABCB.",
        "syllables": [8, 6, 8, 6], "scheme": "ABCB", "repeat": True,
    },
    "Ode": {
        "description": "Elevated lyric poem; flexible line lengths and stanza rhyme.",
        "syllables": [10, 10, 10, 10], "scheme": "ABAB", "repeat": True,
    },
    "Shakespearean Sonnet": {
        "description": "14 lines, usually 10 syllables each, ABAB CDCD EFEF GG.",
        "syllables": [10] * 14, "scheme": "ABABCDCDEFEFGG", "repeat": False,
    },
    "Petrarchan Sonnet": {
        "description": "14 lines, usually 10 syllables each, ABBAABBACDECDE.",
        "syllables": [10] * 14, "scheme": "ABBAABBACDECDE", "repeat": False,
    },
    "Haiku": {
        "description": "Three lines with a 5-7-5 syllable pattern; normally unrhymed.",
        "syllables": [5, 7, 5], "scheme": "ABC", "repeat": False,
    },
    "Limerick": {
        "description": "Five playful lines, commonly 8-8-5-5-8 syllables, AABBA.",
        "syllables": [8, 8, 5, 5, 8], "scheme": "AABBA", "repeat": False,
    },
    "Elegy": {
        "description": "A reflective poem of mourning; here guided by 10-syllable quatrains.",
        "syllables": [10, 10, 10, 10], "scheme": "ABAB", "repeat": True,
    },
    "Villanelle": {
        "description": "19 lines with ABA tercets and a closing ABAA quatrain.",
        "syllables": [10] * 19, "scheme": "ABA" * 5 + "ABAA", "repeat": False,
    },
    "Blank Verse": {
        "description": "Unrhymed lines of about 10 syllables, traditionally iambic.",
        "syllables": [10], "scheme": "", "repeat": True,
    },
    "Free Verse": {
        "description": "Flexible line lengths, rhythm, syntax and no required rhyme.",
        "syllables": [], "scheme": "", "repeat": True,
    },
    "Lyric": {
        "description": "Song-like stanzas; short, rhythmic lines with ABAB rhyme.",
        "syllables": [8, 8, 8, 8], "scheme": "ABAB", "repeat": True,
    },
    "Epic": {
        "description": "Extended narrative style; long, unrhymed lines of about 10 syllables.",
        "syllables": [10], "scheme": "", "repeat": True,
    },
    "Couplets": {
        "description": "Pairs of rhyming lines, commonly around 10 syllables each.",
        "syllables": [10, 10], "scheme": "AA", "repeat": True,
    },
}


def clean_training_line(line):
    """Remove common corpus annotations and reject obvious non-poetry lines."""
    line = line.replace("\ufeff", "").strip()
    if not line:
        return ""

    # Remove bracketed editorial/metadata material and common markup.
    line = re.sub(r"\[[^\]]*\]", " ", line)
    line = re.sub(r"\{[^}]*\}", " ", line)
    line = re.sub(r"<[^>]*>", " ", line)
    line = re.sub(r"\b(?:CHAPTER|BOOK|PART|SECTION)\s+[IVXLCDM0-9]+\b.*",
                  " ", line, flags=re.I)
    line = re.sub(r"^\s*(?:\d+[\.\):]|[-*•])\s*", "", line)
    line = re.sub(r"\s+", " ", line).strip()

    # Discard likely headers, URLs, attribution lines and mostly non-word text.
    if not line or "http://" in line.lower() or "www." in line.lower():
        return ""
    words = WORD_RE.findall(line)
    if len(words) < 3 or len(words) > 35:
        return ""
    if len(words) and sum(len(w) for w in words) / len(words) < 2:
        return ""
    if line.isupper() and len(words) < 8:
        return ""
    if re.match(r"^(?:copyright|contents|published by|all rights reserved)\b",
                 line, flags=re.I):
        return ""
    if re.fullmatch(r"[\W\d_]+", line):
        return ""
    return line


def syllables(word):
    """Estimate English syllables using spelling rules and exceptions."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    exception = SYLLABLE_EXCEPTIONS.get(" " + w + " ")
    if exception:
        return exception
    if len(w) <= 3:
        return 1
    w = re.sub(r"[^aeiouy]", "", w) if False else w
    groups = re.findall(r"[aeiouy]+", w)
    count = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ye")) and count > 1:
        count -= 1
    if w.endswith("ed") and len(w) > 4 and not w.endswith(("ted", "ded")):
        count -= 1
    if w.endswith("es") and len(w) > 4 and not w.endswith(("ses", "xes", "zes", "ches", "shes")):
        count -= 1
    if w.endswith("le") and len(w) > 2 and w[-3] not in "aeiouy":
        count += 1
    return max(1, count)


def count_syllables(text):
    return sum(syllables(w) for w in WORD_RE.findall(text))


def estimated_stress_pattern(text):
    """
    Return a rough 0/1 stress sequence (0=unstressed, 1=stressed).
    This is deliberately heuristic; true lexical stress needs pronunciation data.
    """
    function_words = {
        "a", "an", "the", "and", "or", "but", "if", "to", "of", "in",
        "on", "at", "by", "for", "from", "with", "as", "is", "are",
        "was", "were", "be", "been", "it", "that", "this", "my", "your",
        "his", "her", "our", "their", "i", "you", "we", "they", "he",
        "she", "me", "him", "them", "us", "can", "could", "would",
        "should", "will", "shall", "may", "might"
    }
    pattern = []
    for word in WORD_RE.findall(text):
        w = word.lower()
        n = syllables(w)
        if w in function_words:
            pattern.extend([0] * n)
        elif n == 1:
            pattern.append(1)
        elif w.endswith(("tion", "sion", "ic", "ity", "ical", "ious")):
            pattern.extend([0] * max(0, n - 2) + [1, 0])
        elif w.endswith(("ee", "eer", "ese", "ette")):
            pattern.extend([0] * (n - 1) + [1])
        else:
            pattern.extend([1] + [0] * (n - 1))
    return pattern


def iambic_penalty(text, target=10):
    """Count mismatches against an approximate iambic (unstressed/stressed) beat."""
    pattern = estimated_stress_pattern(text)
    if not pattern:
        return target
    expected = [i % 2 for i in range(target)]
    actual = pattern[:target]
    mismatch = sum(a != b for a, b in zip(actual, expected))
    mismatch += abs(len(pattern) - target)
    return mismatch


def rhyme_key(word):
    """Approximate rhyme key: final vowel group and following consonants."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    groups = list(re.finditer(r"[aeiouy]+", w))
    if not groups:
        return w[-2:]
    return w[groups[-1].start():]


def rhyme_score(a, b):
    ka, kb = rhyme_key(a), rhyme_key(b)
    if not ka or not kb:
        return 0
    if ka == kb:
        return 3
    if len(ka) >= 2 and len(kb) >= 2 and ka[-2:] == kb[-2:]:
        return 2
    if ka[-1:] == kb[-1:]:
        return 1
    return 0


def last_word(line):
    words = WORD_RE.findall(line)
    return words[-1].lower() if words else ""


class PoetryModel:
    def __init__(self):
        self.lines = []
        self.transitions = defaultdict(Counter)
        self.starts = []
        self.word_lines = defaultdict(list)
        self.endings = []
        self.word_counts = Counter()
        self.trained = False

    def train(self, path):
        lines = []
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            for raw in f:
                cleaned = clean_training_line(raw)
                if cleaned:
                    lines.append(cleaned)

        if not lines:
            raise ValueError("No usable poetry lines were found in TrainingData.txt.")

        self.lines = lines
        self.transitions = defaultdict(Counter)
        self.starts = []
        self.word_lines = defaultdict(list)
        self.endings = []
        self.word_counts = Counter()

        for line in lines:
            tokens = [t.lower() for t in WORD_RE.findall(line)]
            if not tokens:
                continue
            self.starts.append(tokens[0])
            self.endings.append(tokens[-1])
            self.word_counts.update(tokens)
            for i, word in enumerate(tokens):
                self.word_lines[word].append(line)
                if i + 1 < len(tokens):
                    self.transitions[word][tokens[i + 1]] += 1
                if i + 2 < len(tokens):
                    self.transitions[word + " " + tokens[i + 1]][tokens[i + 2]] += 1

        self.trained = True

    def to_dict(self, source_stat):
        return {
            "version": 1,
            "source_mtime": source_stat.st_mtime,
            "source_size": source_stat.st_size,
            "lines": self.lines,
            "transitions": {k: dict(v) for k, v in self.transitions.items()},
            "starts": self.starts,
            "endings": self.endings,
            "word_counts": dict(self.word_counts),
        }

    @classmethod
    def from_dict(cls, data):
        model = cls()
        model.lines = data["lines"]
        model.transitions = defaultdict(Counter, {
            k: Counter(v) for k, v in data["transitions"].items()
        })
        model.starts = data["starts"]
        model.endings = data["endings"]
        model.word_counts = Counter(data["word_counts"])
        for line in model.lines:
            for word in [w.lower() for w in WORD_RE.findall(line)]:
                model.word_lines[word].append(line)
        model.trained = True
        return model

    def save(self, source_stat):
        data = self.to_dict(source_stat)
        with open(MODEL_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    def load_or_train(self):
        if not TRAINING_FILE.exists():
            raise FileNotFoundError(
                "TrainingData.txt was not found.\n\nPut it in the same folder as this program."
            )
        stat = TRAINING_FILE.stat()
        if MODEL_FILE.exists():
            try:
                with open(MODEL_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if (data.get("version") == 1
                    and data.get("source_mtime") == stat.st_mtime
                    and data.get("source_size") == stat.st_size):
                    loaded = PoetryModel.from_dict(data)
                    self.__dict__.update(loaded.__dict__)
                    return len(self.lines), True
            except (OSError, ValueError, KeyError, TypeError):
                pass
        self.train(TRAINING_FILE)
        self.save(stat)
        return len(self.lines), False

    def weighted_next(self, key):
        options = self.transitions.get(key)
        if not options:
            return None
        words, weights = zip(*options.items())
        return random.choices(words, weights=weights, k=1)[0]

    def generate_markov_line(self, topic_words, target, rhyme_word="", max_words=16):
        usable = [w for w in topic_words if w in self.transitions]
        if usable and random.random() < 0.78:
            current = random.choice(usable)
        elif self.starts:
            current = random.choice(self.starts)
        else:
            return ""

        output = [current]
        for _ in range(max_words - 1):
            key = " ".join(output[-2:])
            nxt = self.weighted_next(key)
            if nxt is None:
                nxt = self.weighted_next(output[-1])
            if nxt is None:
                break
            output.append(nxt)
            if target and count_syllables(" ".join(output)) >= target + 2:
                break

        # Try to steer the last word toward a rhyme, using corpus endings.
        if rhyme_word:
            candidates = [w for w in self.endings if rhyme_score(w, rhyme_word) >= 2]
            if candidates:
                ending = random.choice(candidates)
                if output:
                    output[-1] = ending

        line = " ".join(output)
        line = line[0].upper() + line[1:] if line else line
        if line and line[-1] not in ".!?":
            line += random.choice([".", ",", "."])
        return line

    def candidate_lines(self, topic, target, rhyme_word="", attempts=90):
        topic_words = [
            w.lower() for w in WORD_RE.findall(topic)
            if len(w) > 2 and w.lower() not in COMMON_WORDS
        ]
        candidates = []
        for _ in range(attempts):
            if target:
                line = self.generate_markov_line(topic_words, target, "", 18)
            else:
                line = self.generate_markov_line(topic_words, None, "", random.randint(5, 13))
            if not line:
                continue
            # Topic relevance is rewarded; topic words may be absent in the corpus.
            tokens = set(w.lower() for w in WORD_RE.findall(line))
            overlap = len(tokens.intersection(topic_words))
            count = count_syllables(line)
            length_penalty = abs(count - target) if target else 0
            score = overlap * 2.4 - length_penalty * 2.2 + random.random() * 1.5
            if target == 10:
                score -= iambic_penalty(line, 10) * 0.28
            if rhyme_word:
                score += rhyme_score(last_word(line), rhyme_word) * 2.0
            candidates.append((score, line))
        candidates.sort(key=lambda x: x[0], reverse=True)
        return [line for _, line in candidates[:20]]

    def generate_line(self, topic, target=None, rhyme_word="", free=False):
        candidates = self.candidate_lines(topic, target, rhyme_word)
        if candidates:
            # Choose among the best few to avoid identical deterministic output.
            shortlist = candidates[:min(5, len(candidates))]
            return random.choice(shortlist)

        # Fallback: compose a simple topic-led line if the corpus is sparse.
        words = WORD_RE.findall(topic) or ["the", "world"]
        line = " ".join(words[:5]).capitalize()
        return line + "."


def build_line_specs(poem_type, length):
    config = POEM_TYPES[poem_type]
    syllable_pattern = config["syllables"]
    scheme = config["scheme"]
    count = max(1, min(100, int(length)))

    if poem_type == "Villanelle":
        # The classic 19-line form has five tercets followed by one quatrain.
        return [(10, scheme[i] if i < len(scheme) else "") for i in range(19)]
    if poem_type == "Shakespearean Sonnet":
        count = 14
    elif poem_type == "Petrarchan Sonnet":
        count = 14
    elif poem_type == "Haiku":
        count = 3
    elif poem_type == "Limerick":
        count = 5

    specs = []
    for i in range(count):
        target = syllable_pattern[i % len(syllable_pattern)] if syllable_pattern else None
        rhyme = scheme[i % len(scheme)] if scheme else ""
        specs.append((target, rhyme))
    return specs


def make_poem(model, topic, poem_type, length):
    specs = build_line_specs(poem_type, length)
    rhyme_endings = {}
    output = []
    config = POEM_TYPES[poem_type]

    # Villanelle refrains: repeat first and third lines in the traditional positions.
    refrain_a = None
    refrain_b = None
    for i, (target, rhyme_letter) in enumerate(specs):
        if poem_type == "Villanelle":
            if i in (9, 18) and refrain_a:
                output.append(refrain_a)
                continue
            if i in (8, 17) and refrain_b:
                output.append(refrain_b)
                continue

        rhyme_word = rhyme_endings.get(rhyme_letter, "") if rhyme_letter else ""
        line = model.generate_line(topic, target, rhyme_word, poem_type == "Free Verse")

        # Keep rhyme letters linked to the first ending assigned to that letter.
        if rhyme_letter and rhyme_letter not in rhyme_endings:
            rhyme_endings[rhyme_letter] = last_word(line)

        if poem_type == "Villanelle":
            if i == 0:
                refrain_a = line
            elif i == 1:
                refrain_b = line

        output.append(line)

    # Separate stanzas where the form conventionally calls for them.
    if poem_type in ("Ballad", "Ode", "Elegy", "Lyric"):
        stanza_size = 4
    elif poem_type == "Shakespearean Sonnet":
        stanza_size = 4
    elif poem_type == "Petrarchan Sonnet":
        stanza_size = 8
    elif poem_type == "Villanelle":
        stanza_size = 3
    elif poem_type == "Limerick":
        stanza_size = 5
    elif poem_type == "Couplets":
        stanza_size = 2
    else:
        stanza_size = 0

    if stanza_size:
        chunks = ["\n".join(output[i:i + stanza_size])
                  for i in range(0, len(output), stanza_size)]
        poem = "\n\n".join(chunks)
    else:
        poem = "\n".join(output)

    return poem


class PoetryWriterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Poetry Writer")
        self.root.geometry("900x720")
        self.root.minsize(680, 560)
        self.model = PoetryModel()
        self.model_ready = False

        self.build_ui()
        self.root.after(150, self.load_model)

    def build_ui(self):
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="Poetry Writer", font=("TkDefaultFont", 20, "bold")).pack(anchor="w")
        ttk.Label(
            outer,
            text="Create poems using patterns learned from your poetry collection.",
        ).pack(anchor="w", pady=(2, 14))

        settings = ttk.LabelFrame(outer, text="Poem settings", padding=10)
        settings.pack(fill="x")

        ttk.Label(settings, text="Poem type").grid(row=0, column=0, sticky="w")
        self.type_var = tk.StringVar(value="Ballad")
        self.type_box = ttk.Combobox(
            settings, textvariable=self.type_var,
            values=list(POEM_TYPES), state="readonly", width=26
        )
        self.type_box.grid(row=1, column=0, sticky="ew", padx=(0, 12), pady=(3, 8))
        self.type_box.bind("<<ComboboxSelected>>", self.update_description)

        ttk.Label(settings, text="Length (lines)").grid(row=0, column=1, sticky="w")
        self.length_var = tk.IntVar(value=16)
        self.length_spin = ttk.Spinbox(
            settings, from_=1, to=100, textvariable=self.length_var, width=9
        )
        self.length_spin.grid(row=1, column=1, sticky="w", pady=(3, 8))

        ttk.Label(settings, text="Topic").grid(row=2, column=0, columnspan=2, sticky="w")
        self.topic_var = tk.StringVar()
        self.topic_entry = ttk.Entry(settings, textvariable=self.topic_var)
        self.topic_entry.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(3, 8))
        self.topic_entry.insert(0, "the passage of time")

        self.description_var = tk.StringVar()
        ttk.Label(
            settings, textvariable=self.description_var, foreground="#555",
            wraplength=760
        ).grid(row=4, column=0, columnspan=3, sticky="w", pady=(0, 6))

        settings.columnconfigure(0, weight=1)
        settings.columnconfigure(2, weight=1)

        actions = ttk.Frame(outer)
        actions.pack(fill="x", pady=10)
        self.generate_button = ttk.Button(
            actions, text="Generate poem", command=self.generate
        )
        self.generate_button.pack(side="left")
        ttk.Button(actions, text="Save poem", command=self.save_poem).pack(
            side="left", padx=8
        )
        ttk.Button(actions, text="Clear", command=self.clear_poem).pack(side="left")

        self.status_var = tk.StringVar(value="Preparing training data...")
        ttk.Label(outer, textvariable=self.status_var).pack(anchor="w", pady=(0, 6))

        poem_frame = ttk.LabelFrame(outer, text="Your poem", padding=8)
        poem_frame.pack(fill="both", expand=True)
        self.poem_text = tk.Text(
            poem_frame, wrap="word", font=("Georgia", 12),
            undo=True, padx=10, pady=10
        )
        scrollbar = ttk.Scrollbar(poem_frame, orient="vertical", command=self.poem_text.yview)
        self.poem_text.configure(yscrollcommand=scrollbar.set)
        self.poem_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.update_description()

    def update_description(self, event=None):
        name = self.type_var.get()
        self.description_var.set(POEM_TYPES.get(name, {}).get("description", ""))

        fixed = name in ("Shakespearean Sonnet", "Petrarchan Sonnet",
                         "Haiku", "Limerick", "Villanelle")
        if fixed:
            fixed_count = {"Shakespearean Sonnet": 14, "Petrarchan Sonnet": 14,
                           "Haiku": 3, "Limerick": 5, "Villanelle": 19}[name]
            self.length_var.set(fixed_count)
            self.length_spin.configure(state="disabled")
        else:
            self.length_spin.configure(state="normal")

    def load_model(self):
        try:
            self.status_var.set("Training on TrainingData.txt (first run may take a moment)...")
            self.root.update_idletasks()
            line_count, loaded_cache = self.model.load_or_train()
            self.model_ready = True
            if loaded_cache:
                self.status_var.set(f"Model loaded from cache. {line_count:,} poetry lines available.")
            else:
                self.status_var.set(f"Training complete. Learned from {line_count:,} poetry lines.")
        except Exception as exc:
            self.status_var.set("Training could not be completed.")
            messagebox.showerror("Training error", str(exc))

    def generate(self):
        if not self.model_ready:
            messagebox.showwarning("Model not ready", "Wait for training to finish.")
            return
        topic = self.topic_var.get().strip()
        if not topic:
            messagebox.showwarning("Missing topic", "Enter a topic for the poem.")
            return
        poem_type = self.type_var.get()
        try:
            length = int(self.length_var.get())
            if not 1 <= length <= 100:
                raise ValueError
        except (ValueError, tk.TclError):
            messagebox.showwarning("Invalid length", "Choose a length from 1 to 100 lines.")
            return

        try:
            self.generate_button.configure(state="disabled")
            self.status_var.set("Composing poem...")
            self.root.update_idletasks()
            poem = make_poem(self.model, topic, poem_type, length)
            self.poem_text.delete("1.0", "end")
            self.poem_text.insert("1.0", poem)
            self.status_var.set(
                f"Generated {len(poem.splitlines())} lines. "
                "Syllable counts and rhymes are approximate."
            )
        except Exception as exc:
            messagebox.showerror("Generation error", str(exc))
            self.status_var.set("Generation failed.")
        finally:
            self.generate_button.configure(state="normal")

    def save_poem(self):
        poem = self.poem_text.get("1.0", "end-1c").strip()
        if not poem:
            messagebox.showinfo("Nothing to save", "Generate a poem first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
            initialfile="poem.txt"
        )
        if path:
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(poem)
                self.status_var.set(f"Saved poem to {path}")
            except OSError as exc:
                messagebox.showerror("Save error", str(exc))

    def clear_poem(self):
        self.poem_text.delete("1.0", "end")


def main():
    root = tk.Tk()
    PoetryWriterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
