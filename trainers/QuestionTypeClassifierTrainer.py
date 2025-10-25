import os
import numpy as np
import torch.nn as nn
import torch
from tqdm import tqdm
from torch.optim import Adam
from utils.preprocess import PreProcess
from models.QuestionTypeClassifier import QuestionTypeClassifier
from sklearn.metrics import f1_score

def _calculate_f1_score(dataloader, model, device):
    """计算多标签分类的F1分数"""
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for input_data, labels in dataloader:
            labels = labels.to(device)
            mask = input_data['attention_mask'].to(device)
            input_id = input_data['input_ids'].squeeze(1).to(device)
            
            output = model(input_id, mask)
            predictions = torch.sigmoid(output) > 0.5
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    f1 = f1_score(all_labels, all_predictions, average='micro')
    return f1

def train(model, train_data, val_data, learning_rate, epochs, num_classes):
    best_val_acc = 0
    train, val = Dataset(train_data, num_classes), Dataset(val_data, num_classes)
    train_dataloader = torch.utils.data.DataLoader(train, batch_size=2, shuffle=True)
    val_dataloader = torch.utils.data.DataLoader(val, batch_size=2)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    criterion = nn.BCEWithLogitsLoss()  
    optimizer = Adam(model.parameters(), lr=learning_rate)

    if use_cuda:
        model = model.cuda()
        criterion = criterion.cuda()

    for epoch_num in range(epochs):
        total_acc_train = 0
        total_loss_train = 0

        for train_input, train_label in tqdm(train_dataloader):
            train_label = train_label.to(device)
            mask = train_input['attention_mask'].to(device)
            input_id = train_input['input_ids'].squeeze(1).to(device)

            output = model(input_id, mask)

            batch_loss = criterion(output, train_label)
            total_loss_train += batch_loss.item()

            predictions = torch.sigmoid(output) > 0.5
            acc = (predictions == train_label).all(dim=1).sum().item()
            total_acc_train += acc

            model.zero_grad()
            batch_loss.backward()
            optimizer.step()
        # ------ 验证模型 -----------
        total_acc_val = 0
        total_loss_val = 0
        with torch.no_grad():
            for val_input, val_label in val_dataloader:
                # 如果有GPU，则使用GPU，接下来的操作同训练
                val_label = val_label.to(device)
                mask = val_input['attention_mask'].to(device)
                input_id = val_input['input_ids'].squeeze(1).to(device)

                output = model(input_id, mask)

                batch_loss = criterion(output, val_label)
                total_loss_val += batch_loss.item()

                predictions = torch.sigmoid(output) > 0.5
                acc = (predictions == val_label).all(dim=1).sum().item()
                total_acc_val += acc

        # 计算多标签分类的额外指标
        train_f1 = _calculate_f1_score(train_dataloader, model, device)
        val_f1 = _calculate_f1_score(val_dataloader, model, device)
        
        print(
            f'''Epochs: {epoch_num + 1} 
              | Train Loss: {total_loss_train / len(train_data): .3f} 
              | Train Accuracy: {total_acc_train / len(train_data): .3f} 
              | Train F1: {train_f1:.3f}
              | Val Loss: {total_loss_val / len(val_data): .3f} 
              | Val Accuracy: {total_acc_val / len(val_data): .3f}
              | Val F1: {val_f1:.3f}''')

        if total_acc_val > best_val_acc:
            best_val_acc = total_acc_val
            torch.save(model.state_dict(), 'datas/checkpoint/best_QuestionTypeClassifier.pth')
            print(f"保存最佳模型 (验证损失: {total_acc_val:.4f})")



class Dataset(torch.utils.data.Dataset):
    def __init__(self, df, num_labels=6):
        self.labels = df['label'].values
        self.num_labels = num_labels
        self.pre = PreProcess()
        self.texts = [self.pre.tokenize_text(text)
                      for text in df['text']]
        # 将标签转换为多标签格式
        self.multi_labels = self._convert_to_multi_label(df['label'].values)

    def _convert_to_multi_label(self, labels):
        """将单标签转换为多标签格式"""
        multi_labels = []
        for label in labels:
            # 创建二进制向量，如果标签是列表则直接使用，否则转换为one-hot
            if isinstance(label, (list, np.ndarray)):
                # 如果已经是多标签格式
                multi_labels.append(np.array(label, dtype=np.float32))
            else:
                # 如果是单标签，转换为one-hot编码
                one_hot = np.zeros(self.num_labels, dtype=np.float32)
                one_hot[label] = 1.0
                multi_labels.append(one_hot)
        return np.array(multi_labels)

    def classes(self):
        return self.labels

    def __len__(self):
        return len(self.labels)

    def get_batch_labels(self, idx):
        # Fetch a batch of multi-labels
        return torch.tensor(self.multi_labels[idx], dtype=torch.float32)

    def get_batch_texts(self, idx):
        # Fetch a batch of inputs
        return self.texts[idx]

    def __getitem__(self, idx):
        batch_texts = self.get_batch_texts(idx)
        batch_y = self.get_batch_labels(idx)  # 修复变量名错误
        return batch_texts, batch_y


import pandas as pd
from sklearn.model_selection import train_test_split

def main():
    data_path = 'datas/train_data.csv'
    df = pd.read_csv(data_path)

    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])

    num_classes = len(df['label'].unique())
    model = QuestionTypeClassifier(num_labels=num_classes)

    learning_rate = 2e-5
    epochs = 10

    os.makedirs('datas/checkpoint', exist_ok=True)

    print("开始训练...")
    print(f"训练集大小: {len(train_df)}, 验证集大小: {len(val_df)}")
    print(f"类别数量: {num_classes}")

    train(model, train_df, val_df, learning_rate, epochs, num_classes)

    print("训练完成！")


if __name__ == "__main__":
    main()
