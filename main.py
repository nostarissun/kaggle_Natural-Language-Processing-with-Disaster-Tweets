import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments
)
from datasets import Dataset
import warnings
warnings.filterwarnings('ignore')

class DisasterTweetClassifier:
    """灾难推文分类器"""
    def __init__(self, model_name='cardiffnlp/twitter-roberta-base'):
        """
        初始化分类器
        
        参数:
            model_name: 预训练模型名称
        """
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2
        )
        
      
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def load_data(self, train_path, test_path):
        """
        加载数据
        
        参数:
            train_path: 训练数据路径
            test_path: 测试数据路径
        """
        # 加载数据
 
        self.train_df = pd.read_csv(train_path)
        self.test_df = pd.read_csv(test_path)
        
        print(f"训练集大小: {len(self.train_df)}")
        print(f"测试集大小: {len(self.test_df)}")
        print(f"目标变量分布:\n{self.train_df['target'].value_counts()}")
        
        # 分割训练集和验证集
        self.train_df, self.val_df = train_test_split(
            self.train_df, 
            test_size=0.2, 
            random_state=42, 
            stratify=self.train_df['target']
        )
        
        print(f"训练集分割后: {len(self.train_df)} 训练样本, {len(self.val_df)} 验证样本")
    
    def preprocess_data(self):
        """预处理数据并转换为Hugging Face数据集格式"""
        # 转换为Hugging Face数据集
        train_dataset = Dataset.from_pandas(self.train_df[['text', 'target']])
        val_dataset = Dataset.from_pandas(self.val_df[['text', 'target']])
        test_dataset = Dataset.from_pandas(self.test_df[['text']])
        
        # Tokenize文本
        def tokenize_function(examples):
            return self.tokenizer(
                examples['text'], 
                padding='max_length', 
                truncation=True, 
                max_length=128
            )
        
        self.tokenized_train = train_dataset.map(tokenize_function, batched=True)
        self.tokenized_val = val_dataset.map(tokenize_function, batched=True)
        self.tokenized_test = test_dataset.map(tokenize_function, batched=True)
        
        # 设置格式为PyTorch张量
        self.tokenized_train = self.tokenized_train.rename_column("target", "labels")
        self.tokenized_val = self.tokenized_val.rename_column("target", "labels")
        self.tokenized_train.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])
        self.tokenized_val.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])
        self.tokenized_test.set_format('torch', columns=['input_ids', 'attention_mask'])
    
    def compute_metrics(self, eval_pred):
        """计算评估指标"""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        return {
            'accuracy': accuracy_score(labels, predictions),
            'f1': f1_score(labels, predictions)
        }
    
    def train(self, output_dir='./results', epochs=3, batch_size=16):
        """训练模型"""
        # 训练参数
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=2e-5,
            weight_decay=0.01,
            eval_strategy='epoch',     
            save_strategy='epoch',
            load_best_model_at_end=True,
            metric_for_best_model='f1',
            greater_is_better=True,
            logging_dir='./logs',
            logging_steps=100,
            fp16=torch.cuda.is_available(),
            report_to='none'
        )
        
        # 创建Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.tokenized_train,
            eval_dataset=self.tokenized_val,
            compute_metrics=self.compute_metrics
        )
        
        # 训练前评估
        print("训练前评估:")
        eval_results = trainer.evaluate()
        print(eval_results)
        
        # 训练模型
        print("\n开始训练...")
        trainer.train()
        
        # 训练后评估
        print("\n训练后评估:")
        eval_results = trainer.evaluate()
        print(eval_results)
        
        # 保存模型
        trainer.save_model(f"{output_dir}/final_model")
        print(f"模型已保存到 {output_dir}/final_model")
        
        self.trainer = trainer
        return trainer
    
    def predict(self):
        """在测试集上进行预测"""
        if not hasattr(self, 'trainer'):
            print("请先训练模型")
            return
        
        # 进行预测
        predictions = self.trainer.predict(self.tokenized_test)
        pred_probs = torch.softmax(torch.tensor(predictions.predictions), dim=1).numpy()
        pred_labels = np.argmax(pred_probs, axis=1)
        
        # 创建提交文件
        submission = pd.DataFrame({
            'id': self.test_df['id'],
            'target': pred_labels
        })
        
        # 保存提交文件
        submission.to_csv('res.csv', index=False)
        print("提交文件已保存为 res.csv")
        
        # 分析预测结果
        print("\n预测结果分布:")
        print(submission['target'].value_counts())
        
        return submission

def main():
    """主函数"""
    # 初始化分类器 - 使用大型模型
    classifier = DisasterTweetClassifier('./twitter-roberta-large-2022-154m')
    
    # 加载数据
    classifier.load_data('train.csv', 'test.csv')
    
    # 预处理数据
    classifier.preprocess_data()
    
    # 训练模型 - 使用较小的批次大小以适应大型模型
    classifier.train(epochs=3, batch_size=8)
    
    # 进行预测
    submission = classifier.predict()
    
    return submission


def eval_on_train(checkpoint_dir="./results/final_model/"):
    """加载已训练模型并在训练集上评估准确率"""
    cls = DisasterTweetClassifier("./twitter-roberta-large-2022-154m")
    # cls.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    cls.model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)

    # 读取并 tokenize 训练集
    train_df = pd.read_csv("train.csv")

        # 添加采样：只使用部分数据进行评估
    sample_ratio = 0.1
    sample_size = int(len(train_df) * sample_ratio)
    train_df = train_df.sample(n=sample_size, random_state=42)
    print(f"评估使用 {sample_ratio:.1%} 的训练数据 ({len(train_df)} 个样本)")
    
    # 创建数据集
    train_dataset = Dataset.from_pandas(train_df[['text', 'target']])

    
    train_dataset = Dataset.from_pandas(train_df[['text', 'target']])
    def tok(examples):
        return cls.tokenizer(examples['text'], padding='max_length', truncation=True, max_length=128)
    tokenized_train = train_dataset.map(tok, batched=True)
    tokenized_train = tokenized_train.rename_column("target", "labels")
    tokenized_train.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])

    # 计算指标
    from transformers import Trainer, TrainingArguments
    from sklearn.metrics import accuracy_score, f1_score
    def comp(pred):
        preds, labels = pred
        preds = np.argmax(preds, axis=-1)
        return {'accuracy': accuracy_score(labels, preds), 'f1': f1_score(labels, preds)}

    args = TrainingArguments(output_dir='.', report_to='none')
    trainer = Trainer(model=cls.model, args=args, compute_metrics=comp)
    res = trainer.evaluate(tokenized_train)

    print(f"准确率: {res['eval_accuracy']:.4f}")
    print(f"F1: {res['eval_f1']:.4f}")
    return res





if __name__ == "__main__":
    eval_on_train()         # 训练集上评估
    # submission = main()   #训练模型