import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from datasets import load_dataset
import nltk
from transformers import BertTokenizer, BertModel

# IMDB Dataset preparation
imdb_data = load_dataset('imdb')

from transformers import AlbertTokenizer

tokenizer = AlbertTokenizer.from_pretrained("albert-base-v2")

class IMDBDataset(Dataset):
    def __init__(self, data, tokenizer, max_sentence_length=48):
        self.data = data
        self.tokenizer = tokenizer
        self.max_sentence_length = max_sentence_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = self.data[idx]['text']
        label = self.data[idx]['label']
        sentences = nltk.sent_tokenize(text)
        input_ids = [tokenizer.encode(sentence, max_length=self.max_sentence_length, truncation=True, padding='max_length') for sentence in sentences]
        attention_masks = [[1 if token_id != tokenizer.pad_token_id else 0 for token_id in sentence] for sentence in input_ids]
        return {'input_ids': torch.tensor(input_ids, dtype=torch.long),
                'attention_mask': torch.tensor(attention_masks, dtype=torch.long),
                'label': torch.tensor(label, dtype=torch.long)}

train_dataset = IMDBDataset(imdb_data['train'], tokenizer)
test_dataset = IMDBDataset(imdb_data['test'], tokenizer)

train_5_percent = int(len(train_dataset) * 0.05)
test_5_percent = int(len(test_dataset) * 0.05)

# Calculate the number of samples for the remaining 90%
train_95_percent = len(train_dataset) - train_5_percent
test_95_percent = len(test_dataset) - test_5_percent

# Split the datasets into 10% and 90%
train_data_5_percent, _ = random_split(train_dataset, [train_5_percent, train_95_percent])
test_data_5_percent, _ = random_split(test_dataset, [test_5_percent, test_95_percent])

def pad_collate(batch):
    max_num_sentences = max([item['input_ids'].shape[0] for item in batch])

    input_ids_batch = []
    attention_masks_batch = []

    for item in batch:
        num_sentences = item['input_ids'].shape[0]
        pad_length = max_num_sentences - num_sentences
        input_ids = torch.cat([item['input_ids'], torch.zeros(pad_length, item['input_ids'].shape[1], dtype=torch.long)], dim=0)
        attention_mask = torch.cat([item['attention_mask'], torch.zeros(pad_length, item['attention_mask'].shape[1], dtype=torch.long)], dim=0)

        input_ids_batch.append(input_ids)
        attention_masks_batch.append(attention_mask)

    input_ids_tensor = torch.stack(input_ids_batch, dim=0)
    attention_masks_tensor = torch.stack(attention_masks_batch, dim=0)
    labels_tensor = torch.tensor([item['label'] for item in batch], dtype=torch.long)

    return {'input_ids': input_ids_tensor, 'attention_mask': attention_masks_tensor, 'label': labels_tensor}

train_loader = DataLoader(train_data_5_percent, batch_size=2, shuffle=True, collate_fn=pad_collate)
test_loader = DataLoader(test_data_5_percent, batch_size=2, shuffle=True, collate_fn=pad_collate)

# Model
bert_model = BertModel.from_pretrained('albert-base-v2')
num_labels = 2

class BertClassifier(nn.Module):
    def __init__(self, bert_model, num_labels):
        super(BertClassifier, self).__init__()
        self.bert_model = bert_model
        self.classifier = nn.Linear(bert_model.config.hidden_size, num_labels)
        self.dropout = nn.Dropout(0.1)
        self.softmax = nn.Softmax(dim=1)
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        self.leaky_relu = nn.LeakyReLU()
        self.elu = nn.ELU()
        self.gelu = nn.GELU()
        self.linear = nn.Linear(bert_model.config.hidden_size, 1)
        self.log_softmax = nn.LogSoftmax(dim=1)
        self.softmax_cross_entropy_loss = nn.CrossEntropyLoss()
        self.nll_loss = nn.NLLLoss()
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCELoss()
        self.bce_with_logits_loss = nn.BCEWithLogitsLoss()
        self.hinge_loss = nn.HingeLoss()
        