import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, BertModel


class QuestionTypeClassifier(nn.Module):
    def __init__(self, num_labels=6):
        super(QuestionTypeClassifier, self).__init__()
        self.bert = BertModel.from_pretrained('valuesimplex-ai-lab/FinBERT2-base')
        self.dropout = nn.Dropout(0.1) 
        self.linear = nn.Linear(768, num_labels)


    def forward(self, input_id, mask):
        _, pooled_output = self.bert(input_ids=input_id, attention_mask=mask, return_dict=False)
        dropout_output = self.dropout(pooled_output)
        logits = self.linear(dropout_output)
        return logits

