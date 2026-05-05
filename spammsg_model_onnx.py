from transformers import AutoTokenizer
import transformers
print("Transformers version:", transformers.__version__)
from datasets import Dataset
from transformers import (
    DistilBertTokenizerFast, 
    DistilBertForSequenceClassification, 
    TrainingArguments, 
    Trainer
)
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import numpy as np
import torch
from pathlib import Path
from transformers.onnx import export
from transformers.onnx.features import FeaturesManager

# ==== 1. Dummy Data ====
labels = [
    'ham', 'spam', 'ham', 'spam', 'ham',
    'spam', 'ham', 'spam', 'ham', 'spam',
    'ham', 'spam', 'ham', 'spam', 'ham',
    'spam', 'ham', 'spam', 'ham', 'spam',
    'ham', 'spam', 'ham', 'spam', 'ham',
    'spam', 'ham', 'spam', 'ham', 'spam',
    'ham', 'spam', 'ham', 'spam', 'ham',
    'spam', 'ham', 'spam', 'ham', 'spam',
    'ham', 'spam', 'ham', 'spam', 'ham'
]

texts = [
    'Hey, how are you doing?',
    'Win a FREE iPhone now!!!',
    'Are we still on for lunch?',
    'Congratulations, you have won a prize!',
    'Let’s catch up tomorrow.',
    'Claim your $1000 gift card now!',
    'Can you send me the notes?',
    'Limited time offer, act now!',
    'I\'ll be there in 10 minutes.',
    'Exclusive deal just for you!',
    'Happy birthday!',
    'Get cash fast, no credit check!',
    'What time is the meeting?',
    'You have been selected for a survey.',
    'Dinner at 7?',
    'Earn money from home easily!',
    'Did you complete the assignment?',
    'Urgent! Your account is compromised.',
    'Thanks for the update!',
    'Click here to win a trip!',
    'Let\'s meet at the coffee shop.',
    'You are pre-approved for a loan!',
    'Please find the attachment.',
    'Lowest insurance rates guaranteed!',
    'Join the Zoom call now.',
    'Congratulations! You’ve won!',
    'Where should we go today?',
    'Unlock your special bonus now!',
    'See you at the party!',
    'Important notice: Final warning!',
    'Call me when you\'re free.',
    'You’re a lucky winner!',
    'How’s the new job?',
    'Get rich quick with this scheme!',
    'Let’s plan a movie night.',
    'Your account will be deactivated!',
    'Lunch at our usual place?',
    'Hurry up! Limited slots left!',
    'Good luck with your exam!',
    'Don\'t miss this limited-time deal!',
    'That sounds perfect!',
    'Act now to claim your reward!',
    'Catch you later!',
    'Earn $5000 from your phone!',
    'Meeting postponed to tomorrow.'  
]

# ==== 2. Encode labels ====
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(labels)

# ==== 3. Create dataset ====
data = {"text": texts, "label": encoded_labels}
dataset = Dataset.from_dict(data).train_test_split(test_size=0.2)

# ==== 4. Tokenizer ====
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

def tokenize(example):
    return tokenizer(example["text"], padding="max_length", truncation=True, max_length=32)

tokenized = dataset.map(tokenize, batched=True)

# ==== 5. Model ====
num_labels = len(label_encoder.classes_)  # 2 (ham, spam)
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=num_labels)

# ==== 6. Metrics ====
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    prf = precision_recall_fscore_support(labels, preds, average="binary")
    return {"accuracy": acc, "precision": prf[0], "recall": prf[1], "f1": prf[2]}

# ==== 7. Training ====
args = TrainingArguments(
    output_dir="./spam_model_output",
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=5,
    logging_steps=5,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

trainer.train()

# ==== 8. Save Model ====
output_dir = "./spam_classifier_model"
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
print("✅ Model and tokenizer saved.")

# ==== 9. Export to ONNX ====
onnx_path = Path("spam_classifier.onnx")
model_kind, model_onnx_config = FeaturesManager.check_supported_model_or_raise(model, feature="sequence-classification")
onnx_config = model_onnx_config(model.config)

export(
    preprocessor=tokenizer,
    model=model,
    config=onnx_config,
    opset=14,
    output=onnx_path
)

print(f"✅ Exported ONNX model to: {onnx_path}")
