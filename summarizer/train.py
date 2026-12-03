import os, json, math, time, random
from pathlib import Path
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, Seq2SeqTrainingArguments, Seq2SeqTrainer, set_seed
import evaluate

SEED=42
set_seed(SEED); random.seed(SEED); np.random.seed(SEED)
MODEL_NAME="facebook/bart-base"
TRAIN_SAMPLES=int(os.getenv("TRAIN_SAMPLES","20000"))
EVAL_SAMPLES=int(os.getenv("EVAL_SAMPLES","500"))
MAX_SOURCE_LENGTH=512
MAX_TARGET_LENGTH=128
EPOCHS=1
OUT=Path("bart_summarizer_output"); MODEL_DIR=OUT/"model"; OUT.mkdir(exist_ok=True)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available. Select the college GPU kernel.")
if not torch.cuda.is_bf16_supported():
    raise RuntimeError("BF16 is not supported by the selected GPU.")
print("GPU:",torch.cuda.get_device_name(0))
print("VRAM GiB:",round(torch.cuda.get_device_properties(0).total_memory/1024**3,2),flush=True)

tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME,use_fast=True)
model=AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
model.config.use_cache=False
model.gradient_checkpointing_enable()
ds=load_dataset("cnn_dailymail","3.0.0")
train=ds["train"].shuffle(seed=SEED).select(range(min(TRAIN_SAMPLES,len(ds["train"]))))
valid=ds["validation"].shuffle(seed=SEED).select(range(min(EVAL_SAMPLES,len(ds["validation"]))))
print(f"Dataset subset: {len(train)} train / {len(valid)} validation",flush=True)

def preprocess(batch):
    x=tokenizer(batch["article"],max_length=MAX_SOURCE_LENGTH,truncation=True)
    y=tokenizer(text_target=batch["highlights"],max_length=MAX_TARGET_LENGTH,truncation=True)
    x["labels"]=y["input_ids"]
    return x

train_tok=train.map(preprocess,batched=True,remove_columns=train.column_names,desc="Tokenizing train")
valid_tok=valid.map(preprocess,batched=True,remove_columns=valid.column_names,desc="Tokenizing validation")
collator=DataCollatorForSeq2Seq(tokenizer,model=model,pad_to_multiple_of=8)
rouge=evaluate.load("rouge")

def metrics_fn(pred):
    p,l=pred
    if isinstance(p,tuple): p=p[0]
    p=np.asarray(p)
    if p.ndim == 3: p=np.argmax(p,axis=-1)
    p=np.nan_to_num(p,nan=tokenizer.pad_token_id,posinf=tokenizer.pad_token_id,neginf=tokenizer.pad_token_id)
    p=np.clip(p,0,len(tokenizer)-1).astype(np.int32)
    dp=tokenizer.batch_decode(p.tolist(),skip_special_tokens=True)
    l=np.where(l!=-100,l,tokenizer.pad_token_id)
    l=np.clip(l,0,len(tokenizer)-1).astype(np.int32)
    dl=tokenizer.batch_decode(l.tolist(),skip_special_tokens=True)
    scores=rouge.compute(predictions=[z.strip() for z in dp],references=[z.strip() for z in dl],use_stemmer=True)
    return {k:round(v*100,4) for k,v in scores.items()}

args=Seq2SeqTrainingArguments(
    output_dir=str(OUT/"checkpoints"),num_train_epochs=EPOCHS,learning_rate=3e-5,
    per_device_train_batch_size=2,per_device_eval_batch_size=2,gradient_accumulation_steps=8,
    weight_decay=0.01,warmup_ratio=0.05,bf16=True,gradient_checkpointing=True,
    predict_with_generate=True,generation_max_length=MAX_TARGET_LENGTH,generation_num_beams=2,
    eval_strategy="no",save_strategy="steps",save_steps=250,save_total_limit=2,load_best_model_at_end=False,
    logging_steps=25,
    dataloader_num_workers=2,optim="adamw_torch",report_to="none",seed=SEED
)
trainer=Seq2SeqTrainer(model=model,args=args,train_dataset=train_tok,eval_dataset=valid_tok,
    processing_class=tokenizer,data_collator=collator,compute_metrics=metrics_fn,
    )
start=time.time()
train_result=trainer.train()
elapsed=time.time()-start
MODEL_DIR.mkdir(parents=True,exist_ok=True)
trainer.save_model(str(MODEL_DIR)); tokenizer.save_pretrained(str(MODEL_DIR))
try:
    eval_result=trainer.evaluate(max_length=MAX_TARGET_LENGTH,num_beams=2)
except Exception as exc:
    eval_result={"evaluation_error":repr(exc)}
report={"base_model":MODEL_NAME,"dataset":"cnn_dailymail 3.0.0","train_samples":len(train),
"validation_samples":len(valid),"epochs":EPOCHS,"max_source_length":MAX_SOURCE_LENGTH,
"max_target_length":MAX_TARGET_LENGTH,"training_seconds":round(elapsed,2),
"gpu":torch.cuda.get_device_name(0),"train_metrics":train_result.metrics,"evaluation_metrics":eval_result}
(OUT/"metrics.json").write_text(json.dumps(report,indent=2,default=float))
print(json.dumps(report,indent=2,default=float),flush=True)

model=trainer.model; model.config.use_cache=True; model.eval()
sample="The city council approved a new public transport plan on Tuesday. The plan adds electric buses, extends late-night service and introduces discounted passes for students. Officials said the changes will begin next spring."
inputs=tokenizer(sample,return_tensors="pt",max_length=MAX_SOURCE_LENGTH,truncation=True).to(model.device)
with torch.inference_mode(): out=model.generate(**inputs,max_new_tokens=90,num_beams=4,no_repeat_ngram_size=3)
print("SMOKE TEST:",tokenizer.decode(out[0],skip_special_tokens=True),flush=True)
print("MODEL_DIR:",MODEL_DIR.resolve(),flush=True)
