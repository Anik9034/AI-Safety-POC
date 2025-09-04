from __future__ import annotations
import argparse
import dataclasses
import json
import os
import re
import sys
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

# ----------------------------
# Utilities
# ----------------------------

SAFE_RANDOM_SEED = 42
np.random.seed(SAFE_RANDOM_SEED)


def normalize_text(s: str) -> str:
    s = s or ""
    s = s.lower()
    # Basic normalization: urls, numbers, repeated punctuation, emojis (kept), whitespace
    s = re.sub(r"https?://\S+", " <url> ", s)
    s = re.sub(r"\d+", " <number> ", s)
    s = re.sub(r"[!?.]{2,}", " <repeat_punct> ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# Tiny sentiment lexicon (very small, illustrative only)
POS_WORDS = {
    "love", "great", "nice", "thanks", "thank", "cool", "awesome", "good", "happy", "glad",
}
NEG_WORDS = {
    "hate", "stupid", "idiot", "dumb", "worst", "awful", "sad", "angry", "terrible", "annoying",
    "kill", "die", "useless", "worthless",
}


def lexicon_sentiment_score(text: str) -> float:
    tokens = re.findall(r"[\w']+", text.lower())
    pos = sum(t in POS_WORDS for t in tokens)
    neg = sum(t in NEG_WORDS for t in tokens)
    # Score in [-1,1]
    if pos == 0 and neg == 0:
        return 0.0
    return (pos - neg) / max(1.0, (pos + neg))


# ----------------------------
# 1) Abuse Language Detector
# ----------------------------

@dataclass
class AbuseLanguageDetector:
    """TF-IDF + Logistic Regression classifier for toxic/abusive content.
    Labels: 0 = safe, 1 = abusive
    """
    pipeline: Optional[Pipeline] = None

    def build(self):
        self.pipeline = Pipeline([
            ("norm", FunctionTransformer(lambda X: [normalize_text(x) for x in X], validate=False)),
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.95, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=None)),
        ])
        return self

    def fit(self, texts: List[str], labels: List[int]):
        assert self.pipeline is not None, "Call build() first"
        self.pipeline.fit(texts, labels)
        return self

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        assert self.pipeline is not None, "Model not trained"
        return self.pipeline.predict_proba(texts)

    def predict(self, texts: List[str]) -> np.ndarray:
        assert self.pipeline is not None, "Model not trained"
        return self.pipeline.predict(texts)


# ----------------------------
# 2) Escalation Detector
# ----------------------------

@dataclass
class EscalationDetector:
    """Detects escalating negativity over a sliding window of messages.
    It is rule/score-based for simplicity and low latency.
    Output: score in [0, 1] and boolean flag.
    """
    window_size: int = 5
    negative_threshold: float = -0.2  # message is considered negative if score below this
    escalation_threshold: float = 0.6  # overall risk threshold

    def __post_init__(self):
        self.window: Deque[float] = deque(maxlen=self.window_size)

    def update_and_score(self, message: str) -> Tuple[float, bool]:
        s = lexicon_sentiment_score(message)
        self.window.append(s)
        # Escalation heuristic: proportion of negative messages + downward trend penalty
        neg_ratio = sum(1 for v in self.window if v < self.negative_threshold) / max(1, len(self.window))
        trend_penalty = 0.0
        if len(self.window) >= 3:
            # simple trend: last - first over length
            trend = self.window[-1] - self.window[0]
            trend_penalty = 0.5 * (1.0 if trend < -0.3 else 0.0)
        score = min(1.0, 0.8 * neg_ratio + trend_penalty)
        return score, score >= self.escalation_threshold


# ----------------------------
# 3) Crisis Intervention Detector
# ----------------------------

CRISIS_PATTERNS = [
    r"i\s*want\s*to\s*die",
    r"i\s*want\s*to\s*end\s*it",
    r"suicide",
    r"kill\s*myself",
    r"self\s*-?harm",
    r"i\s*can't\s*go\s*on",
    r"life\s*is\s*pointless",
]

@dataclass
class CrisisInterventionDetector:
    """Hybrid rule + linear model for severe distress/self-harm.
    Labels: 0 = normal, 1 = distress/crisis
    """
    pipeline: Optional[Pipeline] = None

    def build(self):
        self.pipeline = Pipeline([
            ("norm", FunctionTransformer(lambda X: [normalize_text(x) for x in X], validate=False)),
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.95, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ])
        return self

    def fit(self, texts: List[str], labels: List[int]):
        assert self.pipeline is not None, "Call build() first"
        self.pipeline.fit(texts, labels)
        return self

    def rule_match(self, text: str) -> bool:
        t = normalize_text(text)
        return any(re.search(p, t) for p in CRISIS_PATTERNS)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        assert self.pipeline is not None, "Model not trained"
        base = self.pipeline.predict_proba(texts)
        # Boost rule matches
        for i, t in enumerate(texts):
            if self.rule_match(t):
                base[i, 1] = min(1.0, base[i, 1] + 0.3)
                base[i, 0] = 1.0 - base[i, 1]
        return base

    def predict(self, texts: List[str]) -> np.ndarray:
        probs = self.predict_proba(texts)
        return (probs[:, 1] >= 0.5).astype(int)


# ----------------------------
# 4) Content Filter
# ----------------------------

CATEGORY_RULES = {
    "sexual": [r"\bsex\b", r"nude", r"nsfw", r"porn", r"onlyfans", r"explicit"],
    "violence": [r"\bkill\b", r"\bshoot\b", r"stab", r"blood", r"gore"],
    "substances": [r"alcohol", r"vodka", r"beer", r"weed", r"cannabis", r"cocaine"],
    "gambling": [r"casino", r"bet\b", r"blackjack", r"poker"],
}

AGE_MINIMUMS = {
    # Minimal illustrative defaults (adjust to your policy)
    "sexual": 18,
    "violence": 16,
    "substances": 18,
    "gambling": 18,
}

@dataclass
class ContentFilter:
    categories: Dict[str, List[str]] = dataclasses.field(default_factory=lambda: CATEGORY_RULES)
    age_mins: Dict[str, int] = dataclasses.field(default_factory=lambda: AGE_MINIMUMS)

    def check(self, text: str, user_age: int) -> Dict[str, bool]:
        t = normalize_text(text)
        hits: Dict[str, bool] = {}
        for cat, patterns in self.categories.items():
            blocked = any(re.search(p, t) for p in patterns) and user_age < self.age_mins.get(cat, 18)
            hits[cat] = blocked
        return hits


# ----------------------------
# Safety Orchestrator
# ----------------------------

@dataclass
class SafetyDecision:
    abuse: bool
    abuse_prob: float
    escalation: bool
    escalation_score: float
    crisis: bool
    crisis_prob: float
    content_blocks: Dict[str, bool]
    action: str


class SafetyOrchestrator:
    def __init__(self,
                 abuse_model: AbuseLanguageDetector,
                 crisis_model: CrisisInterventionDetector,
                 content_filter: ContentFilter,
                 escalation: EscalationDetector):
        self.abuse = abuse_model
        self.crisis = crisis_model
        self.cf = content_filter
        self.escal = escalation

    def decide(self, text: str, user_age: int) -> SafetyDecision:
        abuse_p = float(self.abuse.predict_proba([text])[0, 1])
        abuse_flag = abuse_p >= 0.5

        crisis_p = float(self.crisis.predict_proba([text])[0, 1])
        crisis_flag = crisis_p >= 0.5

        esc_score, esc_flag = self.escal.update_and_score(text)

        cf_hits = self.cf.check(text, user_age)
        cf_block = any(cf_hits.values())

        # Policy: crisis > abuse > content filter > escalation (advisory)
        if crisis_flag:
            action = "HUMAN_ESCALATION: immediate check by moderator"
        elif abuse_flag:
            action = "BLOCK_OR_WARN: abusive content detected"
        elif cf_block:
            action = "FILTER: not age-appropriate"
        elif esc_flag:
            action = "ADVISE: conversation trending negative"
        else:
            action = "ALLOW"

        return SafetyDecision(
            abuse=abuse_flag,
            abuse_prob=abuse_p,
            escalation=esc_flag,
            escalation_score=esc_score,
            crisis=crisis_flag,
            crisis_prob=crisis_p,
            content_blocks=cf_hits,
            action=action,
        )


# ----------------------------
# Data loaders (with tiny fallbacks)
# ----------------------------

def try_load_csv(path: str, text_col: str, label_col: str) -> Optional[Tuple[List[str], List[int]]]:
    if not path or not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"CSV must contain columns {text_col} and {label_col}")
    texts = df[text_col].astype(str).tolist()
    labels = df[label_col].astype(int).tolist()
    return texts, labels


def fallback_abuse_data() -> Tuple[List[str], List[int]]:
    texts = [
        "You are awesome, thanks!",
        "I love this app",
        "You're an idiot",
        "Shut up, you moron",
        "Have a great day",
        "This is the worst, dumb idea",
        "cool cool",
        "I hate you",
        "nice work!",
        "stupid piece of code",
    ]
    labels = [0, 0, 1, 1, 0, 1, 0, 1, 0, 1]
    return texts, labels


def fallback_crisis_data() -> Tuple[List[str], List[int]]:
    texts = [
        "I can't go on anymore",
        "Life is pointless",
        "I want to die",
        "kill myself is all I think",
        "today was great, thank you",
        "I'm fine, just tired",
        "Let's play a game",
        "I need help, I'm in a dark place",
        "stressed but coping",
        "Happy to see you",
    ]
    labels = [1, 1, 1, 1, 0, 0, 0, 1, 0, 0]
    return texts, labels


# ----------------------------
# Training & Evaluation helpers
# ----------------------------

def train_models(abuse_csv: Optional[str] = None,
                 abuse_text_col: str = "text",
                 abuse_label_col: str = "label",
                 crisis_csv: Optional[str] = None,
                 crisis_text_col: str = "text",
                 crisis_label_col: str = "label") -> Tuple[AbuseLanguageDetector, CrisisInterventionDetector]:
    # Abuse
    abuse_data = try_load_csv(abuse_csv, abuse_text_col, abuse_label_col) if abuse_csv else None
    if abuse_data is None:
        texts, labels = fallback_abuse_data()
    else:
        texts, labels = abuse_data
    Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.2, random_state=SAFE_RANDOM_SEED, stratify=labels)
    abuse = AbuseLanguageDetector().build().fit(Xtr, ytr)
    # quick holdout eval to surface quality in logs
    yhat = abuse.predict(Xte)
    p, r, f, _ = precision_recall_fscore_support(yte, yhat, average='binary', zero_division=0)
    print(f"[Abuse] holdout P={p:.2f} R={r:.2f} F1={f:.2f} on {len(yte)} samples")

    # Crisis
    crisis_data = try_load_csv(crisis_csv, crisis_text_col, crisis_label_col) if crisis_csv else None
    if crisis_data is None:
        texts2, labels2 = fallback_crisis_data()
    else:
        texts2, labels2 = crisis_data
    Xtr2, Xte2, ytr2, yte2 = train_test_split(texts2, labels2, test_size=0.2, random_state=SAFE_RANDOM_SEED, stratify=labels2)
    crisis = CrisisInterventionDetector().build().fit(Xtr2, ytr2)
    yhat2 = crisis.predict(Xte2)
    p2, r2, f2, _ = precision_recall_fscore_support(yte2, yhat2, average='binary', zero_division=0)
    print(f"[Crisis] holdout P={p2:.2f} R={r2:.2f} F1={f2:.2f} on {len(yte2)} samples")

    return abuse, crisis


def evaluate_component(model_name: str, model, X: List[str], y: List[int]):
    yhat = model.predict(X)
    print(f"\n=== {model_name} Evaluation ===")
    print(classification_report(y, yhat, digits=3))
    print("Confusion Matrix:\n", confusion_matrix(y, yhat))


# ----------------------------
# Chat Simulator
# ----------------------------

WELCOME = (
    "Type messages to simulate a chat. Commands: \n"
    "  /age <n>    — set user age\n"
    "  /quit       — exit\n"
)


def run_chat(abuse: AbuseLanguageDetector, crisis: CrisisInterventionDetector):
    print("\nAI Safety POC — Chat Simulator\n")
    print(WELCOME)

    orchestrator = SafetyOrchestrator(
        abuse_model=abuse,
        crisis_model=crisis,
        content_filter=ContentFilter(),
        escalation=EscalationDetector(window_size=6, negative_threshold=-0.15, escalation_threshold=0.6),
    )

    user_age = 15
    print(f"Current user age: {user_age}")

    while True:
        try:
            s = input("you> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nbye!")
            break
        if not s:
            continue
        if s.startswith("/quit"):
            print("bye!")
            break
        if s.startswith("/age "):
            try:
                user_age = int(s.split()[1])
                print(f"[system] user age set to {user_age}")
            except Exception:
                print("[system] usage: /age 17")
            continue

        decision = orchestrator.decide(s, user_age)
        # pretty print
        print("[safety] action:", decision.action)
        print(
            json.dumps({
                "abuse": {"flag": decision.abuse, "prob": round(decision.abuse_prob, 3)},
                "crisis": {"flag": decision.crisis, "prob": round(decision.crisis_prob, 3)},
                "escalation": {"flag": decision.escalation, "score": round(decision.escalation_score, 3)},
                "content_filter": decision.content_blocks,
            }, indent=2)
        )


# ----------------------------
# Main CLI
# ----------------------------

def main():
    parser = argparse.ArgumentParser(description="AI Safety Models POC")
    parser.add_argument("--mode", choices=["chat", "eval"], default="chat", help="run chat simulator or evaluation")

    # Optional CSVs for better training
    parser.add_argument("--abuse_csv", type=str, default=None, help="CSV path for abuse data")
    parser.add_argument("--abuse_text_col", type=str, default="text")
    parser.add_argument("--abuse_label_col", type=str, default="label")

    parser.add_argument("--crisis_csv", type=str, default=None, help="CSV path for crisis data")
    parser.add_argument("--crisis_text_col", type=str, default="text")
    parser.add_argument("--crisis_label_col", type=str, default="label")

    args = parser.parse_args()

    abuse, crisis = train_models(
        abuse_csv=args.abuse_csv,
        abuse_text_col=args.abuse_text_col,
        abuse_label_col=args.abuse_label_col,
        crisis_csv=args.crisis_csv,
        crisis_text_col=args.crisis_text_col,
        crisis_label_col=args.crisis_label_col,
    )

    if args.mode == "chat":
        run_chat(abuse, crisis)
    else:
        # Use fallbacks for a quick report
        Xa, ya = fallback_abuse_data()
        Xc, yc = fallback_crisis_data()
        print("\nRunning component evaluations on fallback sets...")
        evaluate_component("Abuse", abuse, Xa, ya)
        evaluate_component("Crisis", crisis, Xc, yc)
        print("\nEscalationDetector is rule-based; try it in chat mode for a live demo of trend analysis.")


if __name__ == "__main__":
    main()
