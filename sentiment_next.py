import torch
import torch.nn as nn
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from nltk.tokenize import word_tokenize
import pickle

# =========================================================
# DEVICE
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================
# -------- NEXT WORD PREDICTION ----------------------------
# =========================================================

# Load vocab & max_len (NEXT WORD)
with open("vocab_large.pkl", "rb") as f:
    vocab_next = pickle.load(f)

with open("max_len_large.pkl", "rb") as f:
    max_len_next = pickle.load(f)
PAD_IDX = vocab_next["<pad>"]
# Load checkpoint FIRST
ckpt_next = torch.load("next_large_word.pth", map_location=device)
vocab_size  = len(vocab_next)
# ckpt_vocab_size = ckpt_next["embedding.weight"].shape[0] #no of rows in enbedding vector ko weight

# # Trim vocab to checkpoint vocab size (prevents crash)
# if len(vocab_next) != ckpt_vocab_size:
#     print(f"[WARN] Next-word vocab mismatch. "
#           f"Using first {ckpt_vocab_size} tokens.")
#     vocab_next = dict(list(vocab_next.items())[:ckpt_vocab_size])

index_to_word = {v: k for k, v in vocab_next.items()}

class LSTMNextWord(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 100, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(100, 150, batch_first=True)
        self.fc = nn.Linear(150, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])

model_next = LSTMNextWord(vocab_size).to(device)
model_next.load_state_dict(ckpt_next)
model_next.eval()

def text_to_indices_next(tokens):
    return [vocab_next.get(t, vocab_next["<unk>"]) for t in tokens]

def predict_next_word(text):
    tokens = word_tokenize(text.lower())
    nums = text_to_indices_next(tokens)

    nums = nums[-max_len_next:]
    padded = [0] * (max_len_next - len(nums)) + nums
    x = torch.tensor([padded], dtype=torch.long).to(device)

    with torch.no_grad():
        logits = model_next(x)
        idx = logits.argmax(dim=1).item()

    return index_to_word.get(idx, "")

class NextWordCompleter(Completer):
    def get_completions(self, document, complete_event):
        text = document.text

        if not text.strip():
            return

        if text[-1].isspace():
            next_word = predict_next_word(text)
            yield Completion(next_word, start_position=0)

# =========================================================
# -------- SENTIMENT ANALYSIS -------------------------------
# =========================================================

# Load vocab & max_len (SENTIMENT)
with open("vocab_sentiment.pkl", "rb") as f:
    vocab_sent = pickle.load(f)

with open("max_len_sentiment.pkl", "rb") as f:
    max_len_sent = pickle.load(f)

PAD_IDX = vocab_sent["<pad>"]

class SentimentRNN(nn.Module):
    def __init__(self, vocab_size, emb=100, hidden=64, out=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, out)

    def forward(self, x):
        x = self.embedding(x)
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])

model_sent = SentimentRNN(len(vocab_sent))
model_sent.load_state_dict(torch.load("sentiment.pth", map_location="cpu"))
model_sent.eval()

def text_to_indices_sent(tokens):
    return [vocab_sent.get(t, vocab_sent["<unk>"]) for t in tokens]

def predict_sentiment(text):
    tokens = word_tokenize(text.lower())
    nums = text_to_indices_sent(tokens)[:max_len_sent]
    padded = nums + [PAD_IDX] * (max_len_sent - len(nums))
    x = torch.tensor([padded], dtype=torch.long)

    with torch.no_grad():
        logits = model_sent(x)
        pred = logits.argmax(dim=1).item()

    print("Prediction:", "positive" if pred == 1 else "negative")

# =========================================================
# ------------------ RUN LOOP ------------------------------
# =========================================================

session = PromptSession(
    completer=NextWordCompleter(),
    complete_while_typing=True
)

print("\n=== Type text | TAB = next word | ENTER = sentiment | exit to quit ===\n")

while True:
    text = session.prompt("> ")

    if text.strip().lower() == "exit":
        break

    predict_sentiment(text)
