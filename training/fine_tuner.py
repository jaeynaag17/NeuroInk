import sys
import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize
import torch.optim as optim
import numpy as np

import torch
import torch.nn as nn

class Decoder(nn.Module):
    def __init__(self,d_model=200,out_dim=200):
        super().__init__()
        self.mlp=nn.Sequential(
            nn.Linear(d_model, 2*d_model),
            nn.GELU(),
            nn.Linear(2*d_model, 2*d_model),
            nn.GELU(),
            nn.Linear(2*d_model, out_dim)
            )

    def forward(self,x):
        x=self.mlp(x)
        return x

class LoRA_inproj(nn.Module):
    def __init__(self,d,r=8,alpha=16):
        super().__init__()

        self.r=r
        self.alpha=alpha
        self.scaling=alpha/r

        self.A=nn.Parameter(torch.randn(3*d,r)*0.01)
        self.B=nn.Parameter(torch.zeros(r,d))

    def forward(self,w):
        new_w = w + self.scaling*(self.A @ self.B)
        return new_w
    
class PeftAdapterWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids=None,mask=None, attention_mask=None, **kwargs):
        # Map PEFT-style → your model style
        x = input_ids
        key_padding_mask = (attention_mask == 0) if attention_mask is not None else None

        return self.model(x, mask=mask,key_padding_mask=key_padding_mask)
    
def LoraWrapper(device,encoder,r,alpha,target_modules,dropout,bias="none"):
    from peft import LoraConfig, get_peft_model, TaskType # type: ignore
    lora_config=LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=target_modules,
        lora_dropout=dropout,
        bias=bias,
        task_type=TaskType.FEATURE_EXTRACTION
    )

    wrapped_encoder=PeftAdapterWrapper(model=encoder).to(device)
    peft_model=get_peft_model(wrapped_encoder,lora_config).to(device)
    for layer in peft_model.base_model.model.model.encoder.layers:
        layer.self_attn_t.in_proj_weight.requires_grad=False
        if layer.self_attn_t.in_proj_bias is not None:
            layer.self_attn_t.in_proj_bias.requires_grad=False
        parametrize.register_parametrization(
            layer.self_attn_t,
            "in_proj_weight",
            LoRA_inproj(layer.self_attn_t.embed_dim)
        )
        layer.self_attn_s.in_proj_weight.requires_grad=False
        if layer.self_attn_s.in_proj_bias is not None:
            layer.self_attn_s.in_proj_bias.requires_grad=False
        parametrize.register_parametrization(
            layer.self_attn_s,
            "in_proj_weight",
            LoRA_inproj(layer.self_attn_s.embed_dim)
        )

    return peft_model


def trainer(epochs,model,trainable_params,lr,loader,device,decoder=Decoder(),normalize=False):
    trainable_params = [p for p in model.parameters() if p.requires_grad]+list(decoder.parameters())
    optimizer=optim.AdamW(trainable_params,lr=lr)

    epochs=epochs
    total=len(loader)
    for i in range(epochs):
        running_loss=0
        j=0
        for bmask,x_orig,att_mask in loader:
            bmask=bmask.to(device)
            x_orig=x_orig.to(device)
            att_mask=att_mask.to(device)

            if normalize:
                valid_mask = (att_mask.unsqueeze(1).unsqueeze(-1) == 1).expand_as(x_orig)
                # Extract only the valid EEG data to compute stats
                valid_elements = x_orig[valid_mask]
                mean = valid_elements.mean()
                std = valid_elements.std() + 1e-6
                # Apply normalization only to valid elements, keep padding at 0
                x_orig = torch.zeros_like(x_orig)
                x_orig[valid_mask] = (valid_elements - mean) / std

            embed=model(input_ids=x_orig,mask=bmask,attention_mask=att_mask)
            output=decoder(embed)

            # mask=att_mask.unsqueeze(1).unsqueeze(-1)
            # #print(output.shape,x_orig.shape,mask.shape)
            # loss=((output-x_orig)**2)*mask
            # loss=loss.sum()/ (mask.sum() * x_orig.shape[1] * x_orig.shape[3])
            # running_loss+=loss.item()

            # --- NEW RECONSTRUCTION LOSS ---
            # 1. Add feature dimension so bmask shape becomes (bz, 105, 93, 1)
            # This allows it to broadcast over the 200 feature dimensions
            loss_mask = (bmask == 1).unsqueeze(-1).float()
            
            # 2. Calculate squared error, zeroing out everything that was NOT masked
            squared_error = ((output - x_orig) ** 2) * loss_mask
            
            # 3. Calculate total number of scalar elements that were masked
            # loss_mask.sum() gives total masked patches, output.shape[-1] gives the 200 features
            num_masked_elements = loss_mask.sum() * output.shape[-1]
            
            # 4. Get the exact Mean Squared Error of only the masked region
            # (Added 1e-8 to prevent division by zero in case a batch has 0 masks)
            loss = squared_error.sum() / (num_masked_elements + 1e-8)
            # -------------------------------
            running_loss+=loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sys.stdout.write(f"\rNo of iterations done:{j+1}/{total}     loss:{loss.item()}")
            sys.stdout.flush()
            j+=1
        avg_loss=running_loss/total
        print(f"\n----------{i+1} epochs done     avg_loss:{avg_loss}----------")
        torch.cuda.empty_cache()

    return model