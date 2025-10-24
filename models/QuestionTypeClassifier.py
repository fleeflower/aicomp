import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, BertModel


class QuestionTypeClassifier(nn.Module):
    def __init__(self):
        super(QuestionTypeClassifier, self).__init__()
        self.bert = BertModel.from_pretrained('valuesimplex-ai-lab/FinBERT2-base')
        self.dropout = nn.Dropout(F.dropout)
        self.linear = nn.Linear(768, 6)
        self.relu = nn.ReLU()

    def forward(self, input_id, mask):
        _, pooled_output = self.bert(input_ids=input_id, attention_mask=mask, return_dict=False)
        dropout_output = self.dropout(pooled_output)
        linear_output = self.linear(dropout_output)
        final_layer = self.relu(linear_output)
        return final_layer

