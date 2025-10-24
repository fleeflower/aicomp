import jieba
import unicodedata
import re


class PreProcess(object):
    def __init__(self):
        self.stop_words = {"呢", "呀", "啊", "啦", "吗", "吧", "么", "哦", "哇", "呐", "哈", "唉", "嘛"}
        self.max_length = 10

    def process(self, text):
        """文本预处理主方法"""
        # 统一字符格式（全角转半角）
        text = unicodedata.normalize('NFKC', text)
        text = text.lower()
        text = self._remove_special_chars(text)
        text = self._segment_and_filter(text)
        return text

    def _remove_special_chars(self, text):
        """去除特殊符号，保留中文、英文、数字"""
        return re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9%$@\s]', '', text)

    def _segment_and_filter(self, text):
        """分词并过滤停用词"""
        words = jieba.lcut(text)
        words = [word for word in words
                if word.strip()
                and word not in self.stop_words]
        return "".join(words)

    def tokenize(self, text):
        from transformers import BertTokenizer
        tokenizer = BertTokenizer.from_pretrained('valuesimplex-ai-lab/FinBERT2-base')
        tokens = tokenizer(text, padding='max_length',
                               max_length=self.max_length,
                               truncation=True,
                               return_tensors="pt")
        return tokens

    def tokenize_text(self, text):
        """预处理并且tokenize"""
        return self.tokenize(self.process(text))