
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle

# Load vocab + model
with open("vocab.pkl", "rb") as f:
    word_to_idx, idx_to_word = pickle.load(f)

vocab_size = len(word_to_idx)
embedding_dim = 32
hidden_dim = 1024
context_size = 4  # must match training

class NextWordMLP (nn.Module):
    def __init__(self, vocab_size, embed_dim=32, hidden_dim=1024):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.fc1 = nn.Linear(embed_dim*context_size, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, vocab_size)
        self.act = nn.ReLU()

    def forward (self, x):
        x = self.embed(x)
        x = x.view(x.size(0), -1) # flatten
        x = self.act(self.fc1(x))
        x = self.fc3(x)
        return x

model = NextWordMLP(vocab_size, embedding_dim, hidden_dim)
model.load_state_dict(torch.load("nextword_mlp.pth", map_location=torch.device("cpu")))
model.eval()

st.title("Next-Word Prediction App (MLP)")

seed_text = st.text_input("Enter a starting text:", "the king said")
num_words = st.slider("Number of words to generate", 1, 30, 10)
temperature = st.slider("Temperature", 0.1, 2.0, 1.0)

def generate_text(seed_text, num_words, temperature=1.0):
    words = seed_text.lower().split()
    for _ in range(num_words):
        if len(words) < context_size:
            context = ["<pad>"] * (context_size - len(words)) + words
        else:
            context = words[-context_size:]
        try:
            input_idxs = torch.tensor([[word_to_idx[w] for w in context]], dtype=torch.long)
        except KeyError:
            input_idxs = torch.tensor([[word_to_idx.get("<unk>", 0)] * context_size])
        with torch.no_grad():
            logits = model(input_idxs)
            probs = F.softmax(logits / temperature, dim=-1)
            next_idx = torch.multinomial(probs[0], 1).item()
            next_word = idx_to_word[next_idx]
        words.append(next_word)
    return " ".join(words)

if st.button("Generate"):
    st.write(generate_text(seed_text, num_words, temperature))
