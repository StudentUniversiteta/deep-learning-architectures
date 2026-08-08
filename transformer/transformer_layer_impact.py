import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoConfig, AutoModelForSequenceClassification, get_scheduler
from torch.optim import AdamW
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset = load_dataset("ag_news", trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')

def preprocess(examples):
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)

tokenized_ds = dataset.map(preprocess, batched=True)
tokenized_ds.set_format("torch", columns=['input_ids', 'attention_mask', 'label'])

for n_layers in [2, 4, 6]:
    print(f"\nTesting model with {n_layers} layers...")
    config = AutoConfig.from_pretrained('distilbert-base-uncased', num_labels=4, n_layers=n_layers)
    model = AutoModelForSequenceClassification.from_config(config).to(device)
    
    train_loader = DataLoader(tokenized_ds["train"].select(range(5000)), batch_size=16, shuffle=True)
    optimizer = AdamW(model.parameters(), lr=2e-5)
    
    start = time.time()
    model.train()
    for epoch in range(2):
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            outputs.loss.backward()
            optimizer.step()
            optimizer.zero_grad()
    
    print(f"Time for {n_layers} layers: {time.time()-start:.2f}s")