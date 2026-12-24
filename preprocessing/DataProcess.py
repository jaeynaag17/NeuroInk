import pickle
import torch
import numpy as np
import sys
from torch.utils.data import DataLoader

def data_import(dataset_path):
    with open(dataset_path+"eeg_patches.pkl","rb") as f:
        eeg_patches=pickle.load(f)

    with open(dataset_path+"masked_eeg.pkl","rb") as f:
        masked_patches=pickle.load(f)

    return eeg_patches,masked_patches

def dict_to_cbramod_input(eeg_dict):
    patch_list=[patch for (_,patch) in eeg_dict.items()]
    attention_mask=[1]*len(patch_list)+[0]*(93-len(patch_list))
    patch_list+=[np.zeros(shape=(105,200))]*(93-len(patch_list))
    patch_array=np.stack(patch_list,axis=0)
    patch_array=np.transpose(patch_array,(1,0,2))
    x=torch.tensor(patch_array,dtype=torch.float32)
    return x,attention_mask

def binary_mask_cbramod(binary_mask):
    patch_list=[patch for (_,patch) in binary_mask.items()]
    patch_list+=[np.zeros(shape=(105,))]*(93-len(patch_list))
    patch_array=np.stack(patch_list,axis=0)
    patch_array=patch_array.T
    x=torch.tensor(patch_array,dtype=torch.float32)
    return x

def DataProcess(dataset_path,batch_size,shuffle=True,fine_tune=False):
    eeg_patches,masked_patches=data_import(dataset_path)
    mask_datast=[]
    orig_dataset=[]
    attention_mask=[]
    text=[]
    for subject in masked_patches.keys():
        i=0
        total=len(masked_patches[subject])
        for sentence in masked_patches[subject].keys():

            # process text
            text.append(sentence)

            if fine_tune:
                # process masked eeg
                masked_data=masked_patches[subject][sentence][0][3]
                x=binary_mask_cbramod(masked_data)
                mask_datast.append(x)

            # process original eeg
            orig_data=eeg_patches[subject][sentence]
            y,att_mask=dict_to_cbramod_input(orig_data)
            attention_mask.append(att_mask)
            orig_dataset.append(y)

            sys.stdout.write(f"\rSentence done: {i+1}/{total}")
            sys.stdout.flush()
            i+=1
        print(f"\n--------------------{subject} done--------------------")

    attention_mask=torch.tensor(attention_mask)
    if fine_tune:
        dataset=list(zip(mask_datast,orig_dataset,attention_mask,text))
    else:
        dataset=list(zip(orig_dataset,attention_mask,text))
    loader=DataLoader(dataset,batch_size=batch_size,shuffle=shuffle)

    return loader
    