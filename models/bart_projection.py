import torch.nn as nn
from transformers import BartForConditionalGeneration , BartTokenizer

class Project(nn.Module):
    def __init__(self, d_model=200,d_bart=768, num_ch=105):
        super().__init__()
        
        self.ch_proj=nn.Linear(num_ch,1)
        self.project=nn.Sequential(
            nn.Linear(d_model,d_bart),
            nn.GELU(),
            nn.LayerNorm(d_bart),
            nn.Linear(d_bart,d_bart)
        )

    def forward(self,x):
        x=x.permute(0,2,3,1)
        x=self.ch_proj(x).squeeze(-1)
        x=self.project(x)
        return x
    
class BartModel():
    def __init__(self):
        self.model=BartForConditionalGeneration.from_pretrained("facebook/bart-base")
        self.tokenizer=BartTokenizer("facebook/bart-base")

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=Project()
        bart_model=BartModel()
        self.decoder=bart_model.model
        self.tokenizer=bart_model.tokenizer

    def forward(self,embed,text,att_mask):
        bart_embed=self.project(embed)

        tokens=self.tokenizer(text,padding=True,truncation=True,return_tensors="pt")
        input_ids=tokens.input_ids
        decoder_input_ids=input_ids[:,:-1]
        labels=input_ids[:,1:].clone()
        labels[labels==self.tokenizer.pad_token_id]=-100

        output=self.decoder(encoder_outputs=(bart_embed,),labels=labels,decoder_input_ids=decoder_input_ids,attention_mask=att_mask)
        return output.loss
