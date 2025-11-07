"""
Indian Name Probability Estimator (Torch-Free)
------------------------------------------------
Simulates name2nat-style scoring using heuristics + fuzzy logic.
No PyTorch, no DLLs required.
"""

import os, glob, re
import pandas as pd
from tqdm import tqdm
import bibtexparser
from nameparser import HumanName
from fuzzywuzzy import fuzz

folder_path = "asce_bib_files"
output_csv = "asce_unique_authors_with_prob_torchfree.csv"

# --- Indian name data ---
indian_first_names = {"amit","raj","ravi","ankit","vignesh","abhinav","parth","vivek","pooja","priya","divya","sneha","anjali"}
indian_surnames = {"sharma","kumar","singh","gupta","bhattacharjee","bapat","iyer","reddy","nair","jha","pal","roy"}
non_indian_tokens = {"li","wang","zhang","chen","ali","mohammed","michael","john"}

# --- Helper functions ---
def tokenize(name):
    return re.findall(r"[A-Za-z]+", name.lower())

def similarity(w, vocab):
    return max(fuzz.ratio(w, v) for v in vocab) if vocab else 0

def heuristic_prob(name):
    tokens = tokenize(name)
    if not tokens:
        return 0.0, "no tokens"
    first, last = tokens[0], tokens[-1]
    score, reason = 0, []
    if first in indian_first_names: score += 0.4; reason.append(f"first={first}")
    elif similarity(first, indian_first_names) > 85: score += 0.3; reason.append(f"fuzzy first={first}")
    if last in indian_surnames: score += 0.5; reason.append(f"last={last}")
    elif similarity(last, indian_surnames) > 85: score += 0.35; reason.append(f"fuzzy last={last}")
    if any(t in non_indian_tokens for t in tokens): score -= 0.25; reason.append("non-Indian token")
    return round(max(0,min(1,score)),3), "; ".join(reason)

def pseudo_name2nat_prob(name):
    """Simulated name2nat — pattern-based pseudo-ML scoring"""
    tokens = tokenize(name)
    first, last = (tokens[0] if tokens else ""), (tokens[-1] if tokens else "")
    score = 0.0
    if last.endswith(("arjee","sharma","kumar","pal","bapat")): score += 0.6
    if first.endswith(("esh","ankit","vignesh","deep")): score += 0.3
    if " " in name and len(tokens) >= 2: score += 0.1
    return round(max(0,min(1,score)),3), f"pattern-based pseudo-score (first={first}, last={last})"

# --- Extract authors from .bib files ---
def extract_authors(folder):
    authors = []
    for file in glob.glob(os.path.join(folder, "*.bib")):
        with open(file, encoding="utf-8") as bib:
            db = bibtexparser.load(bib)
        for e in db.entries:
            if "author" in e:
                authors.extend([a.strip() for a in e["author"].replace("\n"," ").split(" and ")])
    return list(dict.fromkeys(authors))

# --- Main ---
authors = extract_authors(folder_path)
rows = []
for a in tqdm(authors, desc="Scoring authors"):
    heur_prob, heur_evd = heuristic_prob(a)
    n2n_prob, n2n_evd = pseudo_name2nat_prob(a)
    final_prob = round(0.6*n2n_prob + 0.4*heur_prob, 3)
    cat = "High" if final_prob>=0.75 else "Medium" if final_prob>=0.4 else "Low"
    rows.append({
        "Author": a,
        "Heuristic_Prob": heur_prob,
        "Pseudo_Name2Nat_Prob": n2n_prob,
        "Final_Prob": final_prob,
        "Category": cat,
        "Heuristic_Evidence": heur_evd,
        "Pseudo_Name2Nat_Evidence": n2n_evd
    })

df = pd.DataFrame(rows)
df.to_csv(output_csv, index=False)
print(f"\n✅ Done! Saved as {output_csv}")
