import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Base paths (always relative to this main.py file)
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "social_posts.csv"
KEYWORDS_PATH = BASE_DIR / "keywords" / "keywords.json"
OUTPUT_PATH = BASE_DIR / "output" / "flagged_posts.json"
CHARTS_DIR = BASE_DIR / "charts"

STOP_WORDS = {
    "the", "is", "in", "at", "of", "on", "and", "a", "to", "for", "with",
    "this", "that", "it", "be", "are", "was", "were", "as", "by", "an",
    "or", "from", "you", "we", "they", "i", "my", "your", "our", "not"
}

# Global state
posts_df = None
keywords = {"threat": set(), "scam": set()}
flagged_posts = []
initial_hash = None


# 1. FORENSIC INTEGRITY (SHA-256)
def hash_file(filepath: Path) -> str:
    """Compute SHA-256 hash of an evidence file in chunks."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


# 2. FILE LOADING & ERROR HANDLING
def load_keywords():
    """Load threat and scam keyword lists into sets."""
    global keywords
    try:
        with open(KEYWORDS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        keywords["threat"] = {w.strip().lower() for w in data.get("threat", [])}
        keywords["scam"] = {w.strip().lower() for w in data.get("scam", [])}
        print(f"Loaded {len(keywords['threat'])} threat & {len(keywords['scam'])} scam keywords.")
    except FileNotFoundError:
        print(f"[Error] Keyword file not found at {KEYWORDS_PATH}")
    except json.JSONDecodeError:
        print("[Error] keywords.json is not valid JSON.")


def load_dataset():
    """Load CSV dataset with encoding fallback and compute initial SHA-256."""
    global posts_df, initial_hash
    if not DATA_PATH.exists():
        print(f"[Error] Dataset not found at {DATA_PATH}")
        return

    initial_hash = hash_file(DATA_PATH)
    print(f"Evidence SHA-256 (BEFORE): {initial_hash}")

    try:
        posts_df = pd.read_csv(DATA_PATH, encoding="utf-8")
    except UnicodeDecodeError:
        print("[Warning] UTF-8 failed. Retrying with latin-1 encoding...")
        posts_df = pd.read_csv(DATA_PATH, encoding="latin-1")
    except Exception as e:
        print(f"[Error] Could not read CSV: {e}")
        return

    # Normalize common column names so any standard social CSV works
    col_map = {}
    for col in posts_df.columns:
        low = col.strip().lower()
        if low in ("text", "post", "content", "message"):
            col_map[col] = "text"
        elif low in ("user", "username", "account", "author", "handle"):
            col_map[col] = "user"
        elif low in ("date", "timestamp", "created_at", "time"):
            col_map[col] = "date"
    posts_df.rename(columns=col_map, inplace=True)

    # Handle missing/empty posts safely
    if "text" not in posts_df.columns:
        print("[Error] CSV must contain a 'text' column.")
        posts_df = None
        return

    before_count = len(posts_df)
    posts_df["text"] = posts_df["text"].fillna("").astype(str)
    posts_df = posts_df[posts_df["text"].str.strip() != ""].copy()
    dropped = before_count - len(posts_df)

    if "user" not in posts_df.columns:
        posts_df["user"] = "unknown"
    if "date" not in posts_df.columns:
        posts_df["date"] = pd.Timestamp.today().strftime("%Y-%m-%d")

    posts_df["date_only"] = pd.to_datetime(posts_df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    posts_df["date_only"] = posts_df["date_only"].fillna("Unknown")

    print(f"Loaded {len(posts_df)} valid posts (skipped {dropped} empty rows).")


# 3. CORE NLP LOGIC
def clean_text(text: str) -> str:
    """Lowercase text and remove URLs and punctuation (keep # and @)."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9#@\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenise(cleaned_text: str) -> list:
    """Split cleaned text into tokens and remove stop words."""
    return [w for w in cleaned_text.split() if w not in STOP_WORDS and len(w) > 1]


def score_post(tokens: list) -> tuple:
    """Score a post against threat and scam keyword sets."""
    token_set = set(tokens)
    matched_threats = sorted(token_set & keywords["threat"])
    matched_scams = sorted(token_set & keywords["scam"])
    score = len(matched_threats) * 2 + len(matched_scams)
    return score, matched_threats, matched_scams


# 4. ANALYSIS & FLAGGING
def run_analysis():
    """Analyse all posts, count words/hashtags/mentions, and save flagged posts."""
    global flagged_posts
    if posts_df is None:
        print("Please load the dataset first (Option 1).")
        return

    flagged_posts = []
    word_counts = Counter()
    hashtag_counts = Counter()
    mention_counts = Counter()

    scores, categories = [], []

    for idx, row in posts_df.iterrows():
        raw_text = row["text"]
        cleaned = clean_text(raw_text)
        tokens = tokenise(cleaned)

        for tok in tokens:
            if tok.startswith("#"):
                hashtag_counts[tok] += 1
            elif tok.startswith("@"):
                mention_counts[tok] += 1
            else:
                word_counts[tok] += 1

        score, m_threats, m_scams = score_post(tokens)
        scores.append(score)

        if score > 0:
            category = "threat & scam" if (m_threats and m_scams) else ("threat" if m_threats else "scam")
            categories.append(category)
            flagged_posts.append({
                "index": int(idx),
                "date": row["date_only"],
                "user": row["user"],
                "text": raw_text,
                "category": category,
                "score": score,
                "matched_threats": m_threats,
                "matched_scams": m_scams,
            })
        else:
            categories.append("clean")

    posts_df["risk_score"] = scores
    posts_df["category"] = categories

    # Save flagged posts to JSON
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(flagged_posts, f, indent=2)

    print(f"\nAnalysis complete! {len(flagged_posts)} posts flagged.")
    print(f"Saved flagged posts to: {OUTPUT_PATH}")
    print("\n--- Top 5 Words ---", word_counts.most_common(5))
    print("--- Top 5 Hashtags ---", hashtag_counts.most_common(5))
    print("--- Top 5 Mentions ---", mention_counts.most_common(5))

    flagged_df = posts_df[posts_df["risk_score"] > 0]
    if not flagged_df.empty:
        print("\n--- Most Active Flagged Accounts ---")
        print(flagged_df["user"].value_counts().head(5))
        print("\n--- Flagged Posts Per Day ---")
        print(flagged_df.groupby("date_only").size())


# 5. VISUALISATION (3 CHARTS)
def generate_charts():
    """Generate keyword bar chart, posts-over-time line chart, and seaborn heatmap."""
    if posts_df is None or "risk_score" not in posts_df.columns:
        print("Please load the dataset (1) and run analysis (3) first.")
        return

    CHARTS_DIR.mkdir(exist_ok=True)
    all_risk_words = keywords["threat"] | keywords["scam"]

    # Chart 1: Keyword Frequency Bar Chart
    kw_counts = Counter()
    day_kw_records = []

    for _, row in posts_df.iterrows():
        tokens = tokenise(clean_text(row["text"]))
        for w in tokens:
            if w in all_risk_words:
                kw_counts[w] += 1
                day_kw_records.append({"date": row["date_only"], "keyword": w})

    if kw_counts:
        top_kw = pd.DataFrame(kw_counts.most_common(10), columns=["Keyword", "Count"])
        plt.figure(figsize=(8, 5))
        sns.barplot(data=top_kw, x="Count", y="Keyword", palette="Reds_r")
        plt.title("Top Flagged Keywords Frequency")
        plt.tight_layout()
        plt.savefig(CHARTS_DIR / "keyword_frequency.png")
        plt.close()

    # Chart 2: Flagged Posts Over Time (Line Chart)
    flagged_df = posts_df[posts_df["risk_score"] > 0]
    if not flagged_df.empty:
        daily = flagged_df.groupby("date_only").size().reset_index(name="Flagged Posts")
        plt.figure(figsize=(9, 4))
        plt.plot(daily["date_only"], daily["Flagged Posts"], marker="o", color="#c0392b")
        plt.title("Flagged Posts Over Time")
        plt.xlabel("Date")
        plt.ylabel("Flagged Posts")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(CHARTS_DIR / "posts_over_time.png")
        plt.close()

    # Chart 3: Seaborn Heatmap of Keywords by Day
    if day_kw_records:
        heat_df = pd.DataFrame(day_kw_records)
        pivot = pd.crosstab(heat_df["keyword"], heat_df["date"])
        plt.figure(figsize=(10, 6))
        sns.heatmap(pivot, annot=True, fmt="d", cmap="YlOrRd")
        plt.title("Risky Keywords Activity by Day")
        plt.tight_layout()
        plt.savefig(CHARTS_DIR / "keyword_heatmap.png")
        plt.close()

    print(f"Charts successfully saved in: {CHARTS_DIR}")


# 6. KEYWORD MANAGEMENT & INTEGRITY CHECK
def manage_keywords():
    print(f"\nCurrent Threat Keywords: {sorted(keywords['threat'])}")
    print(f"Current Scam Keywords:   {sorted(keywords['scam'])}")
    cat = input("Add keyword to ('threat' / 'scam' / press Enter to cancel): ").strip().lower()
    if cat in ("threat", "scam"):
        word = input("Enter new keyword: ").strip().lower()
        if word:
            keywords[cat].add(word)
            print(f"Added '{word}' to {cat} list.")


def verify_integrity():
    if not DATA_PATH.exists() or initial_hash is None:
        print("Load dataset first to record initial SHA-256 hash.")
        return
    final_hash = hash_file(DATA_PATH)
    print(f"\nSHA-256 BEFORE: {initial_hash}")
    print(f"SHA-256 AFTER:  {final_hash}")
    print("INTEGRITY MATCH:", "YES (Evidence Unaltered)" if initial_hash == final_hash else "NO (Modified!)")


# 7. MAIN MENU
def main():
    load_keywords()
    while True:
        print("\n=== SocialPulse Forensic Analyser ===")
        print("1. Load Dataset (CSV) & Hash Evidence")
        print("2. View / Add Threat & Scam Keywords")
        print("3. Run NLP Analysis & Flag Posts")
        print("4. View Flagged Posts")
        print("5. Generate Charts (Bar, Line, Heatmap)")
        print("6. Verify Evidence Integrity (SHA-256)")
        print("7. Exit")

        choice = input("Select an option (1-7): ").strip()
        if choice == "1":
            load_dataset()
        elif choice == "2":
            manage_keywords()
        elif choice == "3":
            run_analysis()
        elif choice == "4":
            if not flagged_posts:
                print("No flagged posts yet. Run option 3 first.")
            else:
                for p in flagged_posts[:10]:
                    print(f"[{p['date']}] @{p['user']} ({p['category']} | score={p['score']}): {p['text']}")
        elif choice == "5":
            generate_charts()
        elif choice == "6":
            verify_integrity()
        elif choice == "7":
            print("Exiting SocialPulse.")
            break
        else:
            print("Invalid choice. Please enter a number between 1 and 7.")


if __name__ == "__main__":
    main()