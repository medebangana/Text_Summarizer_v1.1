from fastapi import FastAPI, Request
from transformers import T5ForConditionalGeneration, T5Tokenizer
from pydantic import BaseModel
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

import re
import torch

obj = FastAPI(title = "Text Summarizer App1", description = "Text_summarizer_using_T5", version="1.1")

model = T5ForConditionalGeneration.from_pretrained("saved_summary_model1/saved_summary_model1")

tokenizer = T5Tokenizer.from_pretrained("saved_summary_model1/saved_summary_model1")

if torch.backends.mps.is_available():
  device = torch.device("mps")
elif torch.cuda.is_available():
  device = torch.device("cuda")
else:
  device = torch.device("cpu")

model.to(device)

templates = Jinja2Templates(directory="templates1")

class DialogueInput(BaseModel):
    dialogue: str

def clean(text):
  text = re.sub(r"\r\n", " ", text) #lines
  text = re.sub(r"\s+", " ", text) #spaces
  text = re.sub(r"<.*?>", " ", text) #html tags <p> <h1>
  text = text.strip().lower()
  return text

def summarize_dialogue(dialogue):
    dialogue = clean(dialogue)

    inputs = tokenizer(
        dialogue,
        max_length = 512,
        padding = "max_length",
        truncation = True,
        return_tensors="pt"
    )

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    model.to(device)

    targets = model.generate(
        input_ids = input_ids,
        attention_mask = attention_mask,
        max_length = 150,
        num_beams = 4,
        early_stopping = True
    )

    summary = tokenizer.decode(targets[0], skip_special_tokens=True)
    return summary

@obj.post("/summarize/")
async def summarize(dialogue_input : DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary" : summary}

@obj.get("/", response_class=HTMLResponse)
async def home(request : Request):
    return templates.TemplateResponse(
        request = request,
        name = "index1.html",
        context = {}
    )
